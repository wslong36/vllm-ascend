# HC Pre kernel 读懂指南

这篇说明面向第一次阅读 AscendC 算子的开发者。目标是解释 PR3B 在 `hc_pre` 的三个 kernel 文件中做了什么，以及这些改动为什么能让 deterministic level 3 下的结果保持 batch 一致。

相关实现文件是：

- `csrc/moe/hc_pre/op_kernel/hc_pre.cpp`
- `csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h`
- `csrc/moe/hc_pre/op_kernel/hc_pre_cube_compute.h`

## 1. 先建立整体认识

`hc_pre` 管理 Hyper-Connections 的 4 条残差流。它把 4 条流按 `pre` 权重合成为模型层的输入，再由 `hc_post` 把 4 条新残差流写回后续层。

![hc_pre 在模型中的作用](../images/hc_pre_role_in_model.png)

简单地看，一次 `hc_pre` 计算可以分成四步：

1. AIV 读取输入并把输入转换为 FP32。
2. AIC 使用 Cube MatMul 计算一部分结果，称为 partial result。
3. AIV 读取多个 partial result，完成平方和、归约、归一化和后处理。
4. kernel 输出 `y`、`post`、`comb_frag`，以及 v3 路径需要的 `pre`。

## 2. hc_pre 在模型前向中的位置和数据形状

在一个 DeepSeek V4 block 中，`hc_pre` 把 4 条残差流合成为 Attention 或 MoE/MLP 能处理的单流 hidden。子层计算结束后，`hc_post` 再把结果扩展回 4 条残差流。

![hc_pre 在一个 block 中的位置](../images/hc_pre_forward_block_position.png)

当 `hc_mult=4` 时，控制量可以看成三组：

- `pre` 有 4 个值，用于把 4 条输入残差流合成为一条 hidden。
- `post` 有 4 个值，用于把子层输出写回 4 条残差流。
- `comb` 是 4×4 矩阵，共 16 个值，用于混合残差流。

![hc_pre 的输入如何变成控制量](../images/hc_pre_algorithm_inputs_outputs.png)

`comb` 还要经过 Sinkhorn 归一化，让每一行和每一列的权重和接近 1。

![comb 矩阵的 Sinkhorn 归一化](../images/hc_pre_sinkhorn_principle.png)

这部分说明了 kernel 最终要生成哪些结果。后面的 AIC/AIV 代码负责高效地计算这些结果，level 3 的改动只约束计算布局和归约顺序，不改变这套算法目标。

## 3. 一次计算中 AIV、AIC 和 workspace 如何协作

`hc_pre` 使用两个阶段。第一阶段准备输入并计算矩阵乘法。第二阶段读取 workspace 并完成向量处理。

![一次 M/K task 中 AIV、AIC 和 workspace 的协作](../images/hc_pre_m_k_aic_aiv_flow.png)

图中的同步标记保证以下顺序：

- AIV 先把输入转换为 FP32，并通过 `CrossCoreSetFlag` 通知 AIC。
- AIC 等待输入准备完成，然后执行 Cube MatMul。
- AIC 将 partial result 写入 workspace 中与 `kBlkDimIdx` 对应的区域。
- AIV 等待 AIC 完成，再读取 partial result 并归约。

`CrossCoreWaitFlag` 和 `CrossCoreSetFlag` 解决的是“数据什么时候可以被下一个阶段读取”。它们本身不决定浮点数相加的顺序。batch 一致性还需要固定 M/K task 的分配、workspace 地址和归约树。

## 4. `hc_pre.cpp` 做了什么

### 3.1 用一个模板函数统一四个入口

PR3B 增加了：

```cpp
template <bool original, bool batchInvariant>
__aicore__ inline void RunHcPreA3(...)
```

这个函数内部仍然按原来的两个阶段执行：

```cpp
HcPreMembaseKSplitCorePart1<DTYPE_X, batchInvariant> op;
op.Process();

HcPreMembaseKSplitCorePart2<DTYPE_X, original, batchInvariant> op2;
op2.Process();
```

`original` 表示原有的输出路径。`batchInvariant` 表示是否使用 level 3 的稳定分块和归约路径。

### 3.2 tiling key 映射

默认路径保持原来的 key：

| tiling key | 模板参数 | 含义 |
| ---: | --- | --- |
| 0 | `original=false, batchInvariant=false` | 默认路径 |
| 1 | `original=true, batchInvariant=false` | 默认 original 路径 |

level 3 使用新增的 key：

| tiling key | 模板参数 | 含义 |
| ---: | --- | --- |
| 2 | `original=false, batchInvariant=true` | level 3 稳定路径 |
| 3 | `original=true, batchInvariant=true` | level 3 original 路径 |

这样做的好处是默认 key 的行为不变。调用方只需要设置 deterministic level，kernel 就会选择对应的模板实例。

## 5. `hc_pre_m_k_split_core.h` 如何分配 M/K task

### 4.1 默认路径

默认路径中，一个 core 根据自己的 block index 找到一个 M/K 分块。`kBlkDimIdx` 来自普通 tiling，因此 batch 变化后，M/K 分块数量和 block 到分块的对应关系可能变化。

### 4.2 level 3 路径

level 3 显式遍历完整的 M/K 网格：

```cpp
uint64_t tasks = tilingData->cubeBlockDimM * tilingData->cubeBlockDimK;
for (uint64_t task = core; task < tasks; task += tilingData->cubeCoreNum) {
    GetMkBlockInfo(task, ...);
    ...
}
```

每个 task 使用固定的二维网格坐标：

```cpp
mBlkDimIdx = task / cubeBlockDimK;
kBlkDimIdx = task % cubeBlockDimK;
```

![默认路径与 level 3 的 M/K task 分配](../images/hc_pre_m_k_task_mapping.png)

level 3 的关键点是把 task 编号、M 分块、K 分块和 partial result 的写入位置固定关联起来。batch 变化可以改变 M 方向需要多少块，但不会改变 K slice 的编号规则。

## 6. workspace 布局为什么必须同步修改

`hc_pre_m_k_split_core.h` 中的 `mmOuterInnerSize_` 是一行 partial result 的 stride。PR3B 将 level 3 的 stride 改为 Cube block 对齐：

```cpp
mmOuterInnerSize_ = CeilAlign(
    N_SIZE,
    batchInvariant ? static_cast<uint64_t>(BLOCK_CUBE)
                   : MM_CACHE_LINE_BYTES / sizeof(float));
```

假设逻辑输出宽度为 24 个 float：

![默认路径与 level 3 的 workspace 布局](../images/hc_pre_m_k_workspace_layout.png)

host 侧、AIC 写入侧和 AIV 读取侧必须使用同一个 stride。以下三个量必须一致：

- `mmParams.nOutSize`
- `mGmOffset * mmOuterInnerSize_`
- `mmOutFp32BufSize_` 以及后续 workspace offset

如果 AIC 按 32 个 float 写入，而 AIV 按 128 个 float 计算地址，AIV 读到的就不是 AIC 刚写入的那一行。这个问题属于地址布局错误，和浮点归约顺序是两个独立问题。

## 7. partial result 为什么需要固定归约树

一个 K 分区只计算完整结果的一部分。假设四个 K slice 产生 `p0`、`p1`、`p2`、`p3`，最终结果需要把它们相加。

默认路径可能按下面的顺序累加：

```text
(((p0 + p1) + p2) + p3)
```

level 3 使用固定的成对归约：

```text
(p0 + p1) + (p2 + p3)
```

![默认路径与 level 3 的归约树](../images/hc_pre_m_k_reduction_tree.png)

FP32 加法存在舍入误差，并且不满足严格的结合律。只要加法顺序改变，最后几位就可能改变。level 3 分支在 `ReduceCompactRows()` 中先计算相邻 lane 的两组和，再计算第二层和：

```cpp
Add(output, input, input[rowFactorAlign], ...);
Add(rowBrcbLocal0, input[2 * rowFactorAlign], input[3 * rowFactorAlign], ...);
PipeBarrier<PIPE_V>();
Add(output, output, rowBrcbLocal0, ...);
```

这段修改固定了四个 K partial 的加法树。它不会改变数学目标，只是让浮点加法的执行顺序稳定。

## 8. `hc_pre_cube_compute.h` 做了什么

### 7.1 把 `enableSquareSum` 改为 `batchInvariant`

`HcCubeCompute` 现在使用：

```cpp
template <bool batchInvariant>
class HcCubeCompute;
```

`HcPreMembaseKSplitCorePart1` 以相同的模板参数创建它：

```cpp
HcCubeCompute<batchInvariant> cubeCompute_;
```

因此 AIC 的计算策略和 AIV 的 workspace、归约策略来自同一个 level 3 开关。

### 7.2 level 3 使用稳定的 inner K tile

`ComputeL0Pairs()` 在默认路径保持 `K_L0_SIZE`。level 3 根据当前 M tile 和 K 长度选择 64、128 或 256 的 inner K tile，并在计算结束后恢复 HF32 模式：

```cpp
uint64_t innerK = K_L0_SIZE;
if constexpr (batchInvariant) {
    if (mmParams.curML1 <= 32 && curKL1Size % 256 == 0) {
        innerK = 256;
    } else if (mmParams.curML1 <= 64 && curKL1Size % 128 == 0) {
        innerK = 128;
    } else if (mmParams.curML1 <= 128 && curKL1Size % 64 == 0) {
        innerK = 64;
    }
    AscendC::SetHF32Mode(1);
}
```

这样做有两个目的：

- inner K tile 与 level 3 的 M/K 分块规则相匹配。
- BF16 输入转换后的 HF32 计算使用明确的模式范围，避免把模式状态泄漏到后续计算。

默认路径仍然按原来的 K tile 和 HF32 开关执行。

## 9. 从代码到结果的完整链路

可以把一次 level 3 调用理解成下面的链路：

1. `hc_pre.cpp` 根据 tiling key 选择 `batchInvariant=true` 的模板实例。
2. `HcPreMembaseKSplitCorePart1` 把输入转换为 FP32，并按固定 M/K task 网格启动 AIC 计算。
3. `HcCubeCompute` 使用匹配的 inner K tile 计算 partial result。
4. 每个 K slice 写到由 `kBlkDimIdx` 确定的 workspace 区域。
5. `HcPreMembaseKSplitCorePart2` 使用同一个 stride 读取 workspace。
6. `ReduceCompactRows()` 按固定的二层归约树合并四份 partial result。
7. 后续向量阶段计算 `post`、`comb_frag`、`pre` 和最终的 `y`。

## 10. 为什么这能解决 batch 一致性问题

batch 一致性要求同一条输入在不同 batch 形状下得到一致结果。原来的问题来自三类变化：

- batch 变化导致 M/K task 网格变化。
- K partial 写入和读取的 stride 可能变化。
- partial result 的浮点加法顺序可能变化。

level 3 现在分别处理了这三类变化：

| 变化来源 | level 3 的处理 |
| --- | --- |
| task 到 M/K 分块的映射变化 | 显式遍历固定的 M/K 网格，并由 `task % cubeBlockDimK` 得到稳定的 K slice |
| AIC 与 AIV 的地址不一致 | `mmOuterInnerSize_`、`nOutSize`、workspace size 使用同一套 Cube 对齐 stride |
| 浮点归约顺序变化 | `ReduceCompactRows()` 使用固定的成对归约树 |

因此，level 3 的重点是固定“partial 写到哪里”和“partial 按什么顺序相加”。默认 level 0、1、2 继续沿用原来的性能优先路径。

## 11. 一句话记忆

`hc_pre` 的 AIC 负责产生 partial result，AIV 负责合并和后处理。PR3B 让 level 3 下的 task 网格、workspace stride、inner K tile 和归约树保持可预测，从而让 batch 改变时同一行输入不会因为执行布局变化而得到不同结果。
