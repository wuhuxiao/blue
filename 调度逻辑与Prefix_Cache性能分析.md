# MindIE调度逻辑与Prefix Cache性能分析

## 一、调度流程梳理

### 1.1 调度入口
调度流程从 `llm_engine.cpp:400` 的 `SchedulerThreadEntry` 方法开始：

```402:482:src/engine/llm_engine.cpp
void LlmEngine::SchedulerThreadEntry(size_t localDPRank)
{
    EnginePerDPSPtr enginePerDP = enginePerDPs_.at(localDPRank);
    // ... 初始化代码 ...
    
    // 4. 执行调度组batch
    auto spanSchedule = PROF(INFO, Domain("Schedule").SpanStart("BatchSchedule", false));
    auto [seqGroupMetadata, scheduleOut] = enginePerDP->scheduler->Schedule(needSync);
    // ...
}
```

### 1.2 Schedule方法核心流程
`scheduler.cpp:194` 的 `Schedule` 方法是核心调度逻辑：

```194:259:src/scheduler/scheduler.cpp
std::pair<SequenceGroupMetaDatas, SchedulerOutputs> Scheduler::Schedule(bool needSync)
{
    // 1. 决定PD优先级
    PDPriorityType pdPriorityType = DecidePDPriority(needSync);
    
    // 2. 准备候选序列（关键步骤）
    ISeqGroupCollectionSPtr data;
    if (static_cast<int32_t>(role_) <= 2) {
        data = PrepCandidatesForPolicy(pdPriorityType, budget);
    } else {
        data = PrepCandidatesForFlex(pdPriorityType, budget);
    }
    
    // 3. 应用调度策略
    PolicyOutput policyOutput;
    if (pdPriorityType == PDPriorityType::PREFILL_FIRST) {
        policyOutput = prefillPolicy_->Apply(budget, data);
    } else {
        policyOutput = decodePolicy_->Apply(budget, data);
    }
    
    // 4. 更新队列
    BackfillConcurrentQueue(policyOutput);
    
    // 5. 统计元数据
    SchedulerOutputs schedulerOut = ConvertToSchedulerOutput(budget, policyOutput);
    // ...
}
```

### 1.3 候选序列准备
`PrepCandidatesForPolicy` 会准备比实际batch size更多的候选序列：

```474:512:src/scheduler/scheduler.cpp
ISeqGroupCollectionSPtr Scheduler::PrepCandidatesForPolicy(PDPriorityType pdPriorityType, SchedulingBudget &budget)
{
    // 准备2倍数量的候选序列
    size_t maxNumForCurIter = budget.maxNumSeqs_ * PREPARE_DATA_EXPANSION_FACTOR; // PREPARE_DATA_EXPANSION_FACTOR = 2
    
    // 从waiting/running/swapped队列中取出候选序列
    // ...
    return seqGrpCollection;
}
```

## 二、Prefix Cache相关代码路径

### 2.1 缓存Token数量计算调用链

在调度策略应用过程中，会计算每个序列的缓存token数量：

**调用链：**
1. `PolicyHelper::GetNumComputeNewUnCachedAndCachedTokens` (policy_helper.cpp:32)
2. → `blockManager_->GetSeqNumCachedTokens(seq)` (policy_helper.cpp:63)
3. → `SelfAttnBlockManager::GetSeqNumCachedTokens` (self_attn_block_manager.cpp:548)
4. → `SeqsBlocksComputedTracker::GetCachedTokensNum` (block_tracker.cpp:127)

### 2.2 核心计算逻辑

```127:173:src/block_manager/block_tracker.cpp
size_t SeqsBlocksComputedTracker::GetCachedTokensNum(const SequenceSPtr &seq)
{
    const std::vector<TokenId> tokenIds = seq->GetTokenIds();
    HashValue extraHash = seq->GetExtraHash();
    bool seqPrefillFlag = seq->IsPrefill();
    if (!enableCaching_ || !seqPrefillFlag) {
        return 0;
    }
    
    // ChunkedPrefill请求只有在初次调度即首块时计算CachedTokens
    bool isFirstChunk = (seq->data_.numComputedTokens_ == 0);
    if (!isFirstChunk) {
        // 非首块，直接从缓存表读取
        // ...
        return cachedTokensNum;
    }

    // 首块需要重新计算
    size_t cachedTokensNum = 0;
    std::vector<HashValue> blockHashes;
    HashValue prevBlockHash = NONE_HASH;
    size_t numFullBlocks = tokenIds.size() / blockSize_;
    size_t rankIdx = 0;
    
    // 关键性能瓶颈：遍历所有block
    for (size_t blockIdx = 0; blockIdx < numFullBlocks; blockIdx++) {
        // 1. 计算一个block的hash value（需要遍历block中的所有token）
        std::vector<TokenId> blockTokenIds;
        for (size_t tokenIdx = blockIdx * blockSize_; tokenIdx < (blockIdx + 1) * blockSize_; tokenIdx++) {
            blockTokenIds.push_back(tokenIds[tokenIdx]);
        }
        HashValue blockHash = ComputeHashValueForSeq(prevBlockHash, blockTokenIds, extraHash);
        blockHashes.push_back(blockHash);
        prevBlockHash = blockHash;
        
        // 2. 查询该block是否命中（unordered_map查找）
        bool cacheBlockFlag = allocator_->FindCachedBlockPrefix(rankIdx, blockHash);
        if (cacheBlockFlag) {
            cachedTokensNum += blockSize_;
        } else {
            break; // 遇到不命中就停止
        }
        rankIdx = (rankIdx + 1) % rankSize_;
    }

    return cachedTokensNum;
}
```

### 2.3 Cache查找实现

```410:420:src/block_manager/prefix_cache_block_allocator.cpp
bool PrefixCacheBlockAllocator::FindCachedBlockPrefix(HashValue blockHash) const
{
    if (blockHash == INVALID_HASH_VALUE) {
        return false;
    }
    // unordered_map查找，平均O(1)，但可能有hash冲突
    auto cachedIt = cachedBlocks_.find(blockHash);
    if (cachedIt != cachedBlocks_.end()) {
        return IsBlockComputed(cachedIt->second);
    }
    return false;
}
```

## 三、性能问题分析

### 3.1 问题定位

**执行路径：** `llm_engine.cpp:402` → `scheduler.cpp:194` → `scheduler.cpp:259`

在开启prefix cache后，从 `llm_engine.cpp:402` 到 `scheduler.cpp:259` 的执行时间过长，主要瓶颈在：

### 3.2 性能瓶颈点

#### 瓶颈1：候选序列数量放大
- **位置：** `scheduler.cpp:480`
- **问题：** `PREPARE_DATA_EXPANSION_FACTOR = 2`，候选序列数量是实际batch size的2倍
- **影响：** 需要对2倍的序列进行prefix cache计算

#### 瓶颈2：每个序列的block遍历
- **位置：** `block_tracker.cpp:152-170`
- **问题：** 
  - 对于长序列，`numFullBlocks = tokenIds.size() / blockSize_` 可能很大
  - 每个block都需要：
    1. 提取token（O(blockSize)）
    2. 计算hash（O(blockSize)）
    3. 查询cache（O(1)平均，但可能有hash冲突）
- **复杂度：** O(序列长度 / blockSize) × O(blockSize) = O(序列长度)

#### 瓶颈3：重复计算
- **位置：** `block_tracker.cpp:136-145`
- **问题：** 虽然非首块会从缓存表读取，但首块每次都要重新计算
- **影响：** 对于新请求或ChunkedPrefill的首块，每次调度都要完整计算

#### 瓶颈4：Hash计算开销
- **位置：** `block_tracker.cpp:158`
- **问题：** `ComputeHashValueForSeq` 需要：
  - 遍历block中的所有token
  - 与前一个block的hash进行组合
  - 与extraHash组合
- **开销：** 对于每个block都要执行，累积开销大

#### 瓶颈5：Cache查找开销
- **位置：** `prefix_cache_block_allocator.cpp:415`
- **问题：** 
  - `cachedBlocks_` 是 `std::unordered_map<HashValue, BlockId>`
  - 虽然平均O(1)，但在cache很大时：
    - Hash冲突可能导致查找退化
    - 内存访问模式不友好（随机访问）
- **影响：** 当prefix cache命中率高时，需要查找的block数量多

### 3.3 具体场景分析

假设场景：
- Batch size = 32
- 候选序列数 = 64 (2倍)
- 平均序列长度 = 2048 tokens
- Block size = 16
- 每个序列平均block数 = 128

**计算量估算：**
- 候选序列数：64
- 每个序列的block数：128
- 总查找次数：64 × 128 = 8192次
- 每次查找包括：
  - Token提取：16次内存访问
  - Hash计算：~16次操作
  - Cache查找：1次unordered_map查找

**总开销：**
- Token提取：8192 × 16 = 131,072次内存访问
- Hash计算：8192次hash计算
- Cache查找：8192次unordered_map查找

### 3.4 与Prefix Cache特性的关联

开启prefix cache后性能下降的原因：

1. **计算频率增加**
   - 未开启时：不需要计算缓存token数量
   - 开启后：每个prefill序列都要计算

2. **计算复杂度高**
   - 需要遍历所有block
   - 每个block都要计算hash和查询cache
   - 序列越长，计算量越大

3. **候选序列放大效应**
   - 候选序列是实际batch的2倍
   - 所有候选序列都要计算，即使最终不会被调度

4. **Cache查找开销**
   - 当cache很大时，unordered_map查找可能变慢
   - 内存访问模式不友好

## 四、优化建议

### 4.1 短期优化

1. **减少候选序列数量**
   - 考虑将 `PREPARE_DATA_EXPANSION_FACTOR` 从2降低到1.5或更小
   - 或者根据prefix cache是否开启动态调整

2. **缓存计算结果**
   - 对于同一个序列，在调度周期内缓存 `GetCachedTokensNum` 的结果
   - 避免重复计算

3. **提前终止优化**
   - 当前实现已经有不命中就break的逻辑
   - 可以考虑更激进的提前终止策略

### 4.2 中期优化

1. **批量Hash计算**
   - 一次性计算所有block的hash，而不是逐个计算
   - 减少函数调用开销

2. **优化Cache数据结构**
   - 考虑使用更高效的hash表实现
   - 或者使用Bloom Filter进行预过滤

3. **异步计算**
   - 将prefix cache计算移到后台线程
   - 在序列进入waiting队列时就开始计算

### 4.3 长期优化

1. **增量计算**
   - 只计算新增的block，而不是重新计算整个序列
   - 维护每个序列的已计算block信息

2. **预计算策略**
   - 在请求到达时就计算prefix cache信息
   - 而不是在调度时才计算

3. **硬件加速**
   - 考虑使用SIMD加速hash计算
   - 或者使用GPU加速（如果适用）

## 五、验证方法

1. **添加性能统计**
   - 在 `GetCachedTokensNum` 中添加耗时统计
   - 在 `PolicyHelper::GetNumComputeNewUnCachedAndCachedTokens` 中添加统计
   - 对比开启/关闭prefix cache的耗时差异

2. **Profile分析**
   - 使用perf或类似工具分析热点
   - 重点关注hash计算和cache查找的耗时

3. **压力测试**
   - 测试不同序列长度下的性能
   - 测试不同cache命中率下的性能
   - 测试不同候选序列数量下的性能

