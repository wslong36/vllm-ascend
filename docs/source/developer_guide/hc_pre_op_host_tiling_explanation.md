# HC Pre op_host tiling 变更说明

对应 PR [#29148](https://github.com/vllm-project/vllm-ascend/pull/29148)。

## 背景

HC Pre 的矩阵乘分为多个 K 分块。每个分块先产生部分结果，后续 kernel 再把这些部分结果归约。浮点加法不满足结合律，因此 K 分块数量或边界变化时，归约结果可能出现细微差异。

原来的 `CalcOpTiling()` 会根据 batch 大小和 AIC 核数动态计算 M、K 分块。相同的行放在不同 batch 中运行时，K 分块可能不同，最终归约顺序也会变化。

## 确定性开关

文件 `csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp` 在 `GetAttr()` 中读取 CANN deterministic level。

```cpp
batchInvariant_ = context_->GetDeterministicLevel() == BATCH_CONSISTENCY_LEVEL;
```

其中 `BATCH_CONSISTENCY_LEVEL` 为 3。该状态保存在 `HcPreTiling` 对象中，后续 tiling、workspace 和 tiling key 逻辑都会使用它。

等级 0、1、2 继续使用原有路径。等级 3 使用固定分块路径。

## 固定 K 分块

等级 3 在 `CalcOpTiling()` 中固定 K 分区数量。

```cpp
singleCoreM = bs_ <= INVARIANT_SMALL_BATCH_LIMIT
    ? AscendC::BLOCK_CUBE
    : INVARIANT_LARGE_TILE_ROWS;
mDimNum = CeilDiv(bs_, singleCoreM);
kDimNum = INVARIANT_K_PARTITIONS;
```

`INVARIANT_K_PARTITIONS` 的值为 6。M 方向仍然根据 batch 大小分配独立行，K 方向始终拆成相同数量的分区。

```cpp
uint64_t splitKSize =
    RoundUp(CeilDiv(kSize, kDimNum), K_MULIT_CORE_SPLIT_BASE_SIZE);
```

随后将分块信息写入 tiling data。这样 batch 变化时，K 分区数量和分区边界保持稳定，为 kernel 使用固定归约树提供基础。

## pre/post 行 tile

在 `CalcMKSplitCoreMembasePart2Tiling()` 中，等级 3 的 pre/post 行 tile 上限从 4 放宽到 16。

```cpp
const int64_t maxRows = batchInvariant_ ? 16 : 4;
prePostRowFactor = std::min(prePostRowFactor, maxRows);
```

等级 3 kernel 按批量行处理 pre/post 阶段，因此 host 侧需要生成匹配的行 tile。这个参数影响 AIV 的行处理方式和 UB 使用量。

## AIV 工作量估计

`CalcVectorCoreNum()` 根据 pre/post 和 Sinkhorn 的估算工作量决定 AIV 核如何分配。

等级 3 使用独立的 pre/post 行工作量系数。

```cpp
const uint64_t rowWorkScale =
    batchInvariant_ ? INVARIANT_PRE_POST_ROW_WORK_SCALE
                    : PRE_POST_ROW_WORK_SCALE;
```

等级 3 一次处理更多行，因此需要使用匹配的工作量估计，避免 pre/post 和 Sinkhorn 两个阶段的负载分配失衡。

## workspace 对齐

等级 3 的 workspace 使用与 kernel compact layout 匹配的对齐方式。

```cpp
uint64_t mmLastAxisSize =
    RoundUp(tilingData_.get_hcMix(),
            batchInvariant_ ? AscendC::BLOCK_CUBE : 128);
```

`mmLastAxisSize` 同时参与 workspace 大小和 kernel 的 stride 计算。host 与 kernel 使用相同的对齐方式，才能保证 partial matmul 结果的地址一致。

## tiling key

原有路径使用 tiling key 0 和 1。等级 3 增加偏移 2。

```cpp
context_->SetTilingKey(
    tilingKey_ + (batchInvariant_ ? INVARIANT_KEY_OFFSET : 0));
```

对应关系如下。

| 原路径 | 等级 3 路径 |
| --- | --- |
| MPMD key 0 | invariant MPMD key 2 |
| Original key 1 | invariant Original key 3 |

kernel 侧可以通过独立 key 选择确定性模板。默认路径保持原有 key 和原有行为。

## op_host 侧的作用

op_host 侧完成四项工作。

1. 识别 deterministic level 3
2. 固定 K 分块数量和边界
3. 生成与确定性 kernel 匹配的行 tile 和 workspace 参数
4. 将等级 3 请求分发到独立 tiling key

op_host 决定计算如何分块。op_kernel 按照这些分块执行固定的累加和归约。两侧配合后，batch 变化不会改变等级 3 的 K 归约结构。
