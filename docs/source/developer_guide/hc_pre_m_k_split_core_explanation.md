# HC Pre 的 `hc_pre_m_k_split_core.h` 如何分配任务和归约结果

本文解读 [PR #29148](https://github.com/vllm-project/vllm-ascend/pull/29148) 的 [A3 实现](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h)。前两篇分别介绍了 [op_host 如何分块](hc_pre_op_host_tiling_explanation.md) 和 [hc_pre.cpp 如何选择模板](hc_pre_cpp_kernel_entry_explanation.md)。

同一行输入单独运行和放进 142 行的 batch 运行时，可能走两套不同的执行路径。要理解等级 3 如何尽量保持两边的计算一致，可以跟着这一行数据看两个阶段。

```text
x 和 hc_fn
    ↓
Part1   AIV 转换输入，AIC 按 (M, K) 分块计算
    ↓
workspace   按 K 分区和全局行号保存矩阵乘部分结果与平方和
    ↓
Part2   AIV 合并各 K 分区的结果，执行 pre/post 和 Sinkhorn
    ↓
y、post、comb_frag 和可选的 pre
```

这里有两次容易混淆的求和。**跨 K 分区求和**把同一个输出元素的多份部分结果合起来。**Sinkhorn 行求和**把同一个 4×4 矩阵中一行的四个元素加起来。PR 新增的两两相加逻辑用于后者。

## 1. 两个阶段如何收到 `batchInvariant`

[Part1](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L25-L26) 和 [Part2](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L257-L258) 都增加了一个布尔模板参数。

```cpp
template <typename T, bool batchInvariant = false>
class HcPreMembaseKSplitCorePart1

template <typename T, bool useOriginal, bool batchInvariant = false>
class HcPreMembaseKSplitCorePart2
```

入口根据 tiling key 实例化模板。key 0、1 对应默认路径，key 2、3 都令 `batchInvariant = true`。Part2 还需要 `useOriginal` 区分 Original 和 MPMD。两个开关相互独立，等级 3 也会使用 Original 路径。

Part1 通过 [`HcCubeCompute<batchInvariant> cubeCompute_`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L244) 把同一开关传给底层 Cube 计算。这样各层可以用 `if constexpr` 在编译期选择实现。

## 2. Part1 如何划分 workspace

[`Init()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L38-L71) 把同一段全局内存划成三个区域。

| 区域 | 用途 | 定位方式 |
| --- | --- | --- |
| `xCastFp32WsGm` | AIV 把 BF16 输入转换成 FP32，供 AIC 读取 | 物理核组编号和双缓冲槽位 |
| `mmOutFp32WsGm` | 每个 K 分区的矩阵乘部分结果 | K 分区编号、全局行号、输出列 |
| `squareSumFp32WsGm` | 每个 K 分区的平方和中间结果 | K 分区编号和全局行号对应的块 |

第一块是核组反复使用的临时空间。后两块的结果要留给 Part2，所以地址要能从数据坐标推导出来。

```cpp
mmOuterInnerSize_ = CeilAlign(
    N_SIZE, batchInvariant ? static_cast<uint64_t>(BLOCK_CUBE)
                           : MM_CACHE_LINE_BYTES / sizeof(float));
mmOutFp32BufSize_ = tilingData->bs * mmOuterInnerSize_;
```

[常量定义](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_base.h#L32-L43) 中 `N_SIZE = 24`，缓存行大小为 512 字节。默认路径将每行对齐到 128 个 FP32 元素。等级 3 按 16 个元素对齐，24 向上取整得到 32。每行占用从 512 字节降为 128 字节。这只描述矩阵乘结果区，整个 workspace 还包含其他区域和最小分配限制。

[host 分配](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp#L548-L563)、Part1 写入、Part2 的 [Original 读取](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L903-L909) 和 [MPMD 读取](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L1069-L1075) 必须采用一致的行跨度，否则后续行的位置和平方和区域的起点就可能算错。

## 3. 一个 task 对应哪一块数据

M 表示输入展开后的行数，K 表示每行参与计算的维度，即 `hc_mult × d`。[`GetMkBlockInfo()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L74-L92) 把一维任务编号还原成二维坐标。

```cpp
uint64_t mBlkDimIdx = curBlockIdx / tilingData->cubeBlockDimK;
uint64_t kBlkDimIdx = curBlockIdx % tilingData->cubeBlockDimK;
kBlkDimIdx_ = kBlkDimIdx;
```

等级 3 的 host 以 6 为目标分区数，按 256 对齐分区宽度，再用 `CeilDiv(kSize, splitKSize)` 得到实际的 `cubeBlockDimK`。只要 K 相同，分区边界就不依赖 batch 行数。

以 `bs = 142`、`hc_mult = 4`、`d = 4096` 为例，K 为 16384，每个完整 K 分区宽 2816，最后一个宽 2304。M 方向的 tile 为 128 行，形成 2 × 6 个任务。

| M 范围（左闭右开） | K0 | K1 | K2 | K3 | K4 | K5 |
| --- | --- | --- | --- | --- | --- | --- |
| [0, 128) | 0 | 1 | 2 | 3 | 4 | 5 |
| [128, 142) | 6 | 7 | 8 | 9 | 10 | 11 |

例如 task 7 的商为 1、余数为 1，所以负责第 128 至 141 行，K 范围为 [2816, 5632)。函数用 `bs` 和 `k` 截断尾块。换一个 batch 后，M tile 的高度可能变化，同一任务编号对应的实际行范围也可能变化。

## 4. 为什么要把物理核号和逻辑任务号分开

[默认路径](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L198-L206) 直接将核组编号传给 `GetMkBlockInfo(core, ...)`。每个核组负责一个网格块，内层循环再把该块的 M 范围分成若干 chunk。

原来的 host 根据可用 AIC 核数选择 M、K 分块。等级 3 把 K 的划分从核数分配中独立出来，逻辑任务总数就可能超过物理核组数。如果继续让每个核组只取一个 task，后面的网格块就会漏算。

## 5. 等级 3 如何覆盖完整的任务网格

[`Process()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L185-L223) 中的关键循环如下，省略了部分实参。

```cpp
uint64_t core = GetBlockIdx();
if ASCEND_IS_AIV {
    core /= NUM_TWO;
}

uint64_t tasks = tilingData->cubeBlockDimM * tilingData->cubeBlockDimK;
for (uint64_t task = core; task < tasks; task += tilingData->cubeCoreNum) {
    GetMkBlockInfo(task, ...);
    for (uint64_t m = mGmBaseOffset; m < mGmEndOffset; m += tilingData->mL1Size) {
        ProcessMChunk(m, mGmEndOffset, kGmStartOffset, kGmEndOffset, curVectorBlockIdx);
    }
}
```

沿用上面的 12 个任务，假设有 4 个核组，按步长 4 取任务。

```text
核组 0    0 → 4 →  8
核组 1    1 → 5 →  9
核组 2    2 → 6 → 10
核组 3    3 → 7 → 11
```

每个 task 只属于 `task % cubeCoreNum` 选出的核组。各核可以先后完成，Part1 仍按逻辑坐标写回结果。以 FP32 元素为单位，矩阵乘结果在本区域内的行首偏移为

```text
(kBlkDimIdx × bs + 全局行号) × mmOuterInnerSize_
```

这样 Part2 就可以按分区编号取数，无需依赖物理核的完成顺序。

## 6. AIC 和 AIV 在一个任务内如何协作

[`ProcessMChunk()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L94-L183) 沿 K 方向分段处理当前 M 块。一个 AIC 配合两个 AIV。两个 AIV 的编号除以 2 得到同一核组编号，同时保留原始编号的奇偶性，用于分担前后半段行。

1. AIV 等待可用缓冲槽位，执行 `CopyIn → CastTwoDim → CopyOut`，把 FP32 输入写入 `xCastFp32WsGm`。
2. AIV 在 `PIPE_MTE3` 上发出 `SYNC_AIV_TO_AIC_FLAG`。AIC 在需要时等待输入就绪，已经预取的数据沿用预取流程。
3. AIC 调用 `cubeCompute_.ComputeDecode(...)`，传入当前和下一缓冲槽位，以及平方和、矩阵乘结果的目标地址。
4. AIC 通过 `SYNC_AIC_TO_AIV_FLAG` 配合缓冲复用。`cvLoopIdx_ % DOUBLE_BUFFER` 让两块缓冲交替使用。

[Part1 末尾的 `SyncAll<false>()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L216-L222) 负责阶段间同步。单次核组握手只协调该组的流水线，Part2 读取各分区结果还需要全局同步。这里的握手流程沿用了原实现，缓冲复用信号所选的流水线另见 [PR #29019](https://github.com/vllm-project/vllm-ascend/pull/29019)。

## 7. Part2 在哪里合并 K 分区

[`Part2::Process()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L1060-L1081) 根据 `useOriginal` 选择路径。两个路径的第二阶段都由 AIV 执行。

| 等级 3 路径 | 分工 |
| --- | --- |
| key 3，Original | `ProcessOriginal()` 在分配到的行内完成 pre/post 和 Sinkhorn |
| key 2，MPMD | 前一组 AIV 执行 `ProcessPrePost()`，其余参与计算的 AIV 执行 `ProcessSinkhorn()` |

注意 `stage1UsedCoreNum = tilingData->cubeBlockDimK`。这个变量在这里代表每行要合并的 K 分区数。以 [`ProcessSinkhornBatch()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L835-L852) 为例，代码先合并 K 方向的部分结果，再调整布局做 Sinkhorn。

```cpp
ReduceSumARAPerf(combFragLocal, mixes2Local, 1, stage1UsedCoreNum,
    curRowFactor * COMPACT_MATRIX_SIZE);
GatherCompactToElementMajor(mixes02ReduceLocal, combFragLocal, curRowFactor);
ProcessCompactSinkhorn(mixes02ReduceLocal, curRowFactor, hcScale2);
```

[`CalcRsqrt()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L453-L465) 和 [`ProcessPrePostBatch()`](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L727-L749) 也用 `ReduceSumARAPerf` 合并各分区结果。PR 保留了这个归约函数，改变的是输入分区的划分和任务遍历方式。

## 8. 原来的 Sinkhorn 四路相加

完成跨 K 求和后，每条输入对应一个 4×4 的组合矩阵。MPMD 路径将多个矩阵中相同位置的元素放在一起，便于向量指令同时处理多条输入。`rowFactorAlign` 表示相邻矩阵元素在这种布局下相隔多少个 FP32 元素。

取一个矩阵的一行，记其四列为 `p0, p1, p2, p3`。[`ReduceCompactRows<false>()` 默认分支](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L560-L568) 逐项累加，按下列顺序求行和。

```text
t0 = p0 + p1
t1 = t0 + p2
sum = t1 + p3
```

相同的四个浮点数按不同顺序相加，中间结果的舍入可能不同。这个行和会用于 [Softmax 和后续的行归一化](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L643-L678)，差异可能传给后面的迭代。

## 9. 等级 3 如何改变行求和顺序

[新增的 `else if constexpr (batchInvariant)` 分支](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L551-L559) 先独立计算两对相邻元素的和，再合并。

```cpp
Add(output, input, input[rowFactorAlign], curRowFactor, COMPACT_HC_MULT, params);
Add(rowBrcbLocal0, input[NUM_TWO * rowFactorAlign], input[3 * rowFactorAlign],
    curRowFactor, COMPACT_HC_MULT, params);
PipeBarrier<PIPE_V>();
params.src0RepStride = rowStride;
params.src1RepStride = rowStride;
Add(output, output, rowBrcbLocal0, curRowFactor, COMPACT_HC_MULT, params);
```

```text
   p0   p1           p2   p3
    └─ + ─┘           └─ + ─┘
     output        rowBrcbLocal0
        └────── + ──────┘
              行和
```

前两条 `Add` 分别把结果写入 `output` 和临时缓冲 `rowBrcbLocal0`。最后一条 `Add` 依赖这两个结果，所以中间设置向量流水屏障。两份中间结果都已经按行紧凑排列，最后一步将两个源的重复步长都改为 `rowStride`。

这段修改只影响 MPMD 的四列求和。`reduceMax = true` 时仍走原有的求最大值分支，列求和仍走 `ReduceCompactCols()`。Original 路径有自己的归约实现。

## 10. 用 142 行回归用例串起两个阶段

[等级 3 回归测试](https://github.com/wslong36/vllm-ascend/blob/1c52b5c5091ec2168f04a35c15095d650e69cf0e/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_pre.py#L566-L585) 把第 0 行复制到第 71 行和第 141 行，先单独运行第 0 行，再运行完整 batch。行号从 0 开始。

| 输入 | Part1 的 M 分块 | 每行的 K 分区数 | Part2 路径 |
| --- | --- | --- | --- |
| 单行参考 | 1 个块，有效 1 行 | 6 | Original，key 3 |
| 142 行 | 2 个块，有效 128 行和 14 行 | 6 | MPMD，key 2 |

第 0 行和第 71 行在首块，第 141 行在尾块。测试对算子返回的每个输出逐字节比较这三行与单行参考值。它同时覆盖了首尾块和两种 Part2 路径。

读这份代码时，可以分别检查三件事。host 是否让相同 K 的分区边界与 batch 大小无关，Part1 是否完整计算并按坐标写回所有任务，Part2 是否在正确的维度上按预期顺序求和。这个用例验证了上述具体形状下的输出一致性，其他形状和整网仍需独立验证。
