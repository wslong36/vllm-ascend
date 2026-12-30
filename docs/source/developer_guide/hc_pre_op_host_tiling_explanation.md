# HC Pre op_host tiling 变更说明

对应 PR [#29148](https://github.com/vllm-project/vllm-ascend/pull/29148)。

## 1. `op_host` 的职责

`op_host` 不执行算子计算，它负责根据输入形状、硬件资源和确定性等级生成 tiling 参数。后面的 AIC、AIV kernel 都按照这些参数执行。

整体流程在 `DoOpTiling()` 中：

```cpp
GetPlatformInfo()
GetShapeAttrsInfoInner()
CalcOpTiling()
GetWorkspaceSize()
PostTiling()
```

PR3B 主要改变了这条流程中的确定性分支。

## 2. 增加等级 3 的开关

文件 `csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp` 增加：

```cpp
constexpr int64_t BATCH_CONSISTENCY_LEVEL = 3;
```

在 `GetAttr()` 中：

```cpp
batchInvariant_ = context_->GetDeterministicLevel() == BATCH_CONSISTENCY_LEVEL;
```

类成员在头文件中增加：

```cpp
bool batchInvariant_ = false;
```

这样同一个算子可以根据 deterministic level 选择不同路径。

- 等级 0、1、2 继续走原有 tiling 和 kernel
- 等级 3 走固定分块和固定归约顺序路径

调用方不需要新增参数，直接复用 CANN 的 deterministic level。

## 3. 原来的问题在 `CalcOpTiling()`

原代码会根据 batch 大小和 AIC 核数动态计算 M、K 分块：

```cpp
mDimNum = std::min(aicCoreNum_, CeilDiv(bs_, M_L1_MAX_SIZE));
kDimNum = aicCoreNum_ / mDimNum;
```

因此 `bs` 变化时，`mDimNum` 和 `kDimNum` 可能变化。

假设：

```text
K = hc_mult * d
```

K 方向被拆成多个分块后，每个分块先计算部分结果，之后再进行归约：

```text
partial_0 + partial_1 + partial_2 + ...
```

浮点加法不满足结合律：

```text
(a + b) + c != a + (b + c)
```

所以 batch 形状变化后，如果 K 分块数量或分块边界变化，最终归约顺序也会变化。即使输入中的某一行完全相同，也可能得到不同结果。

## 4. 等级 3 固定 K 分块

等级 3 进入新的分支：

```cpp
if (batchInvariant_) {
    singleCoreM = bs_ <= INVARIANT_SMALL_BATCH_LIMIT
        ? AscendC::BLOCK_CUBE
        : INVARIANT_LARGE_TILE_ROWS;

    mDimNum = CeilDiv(bs_, singleCoreM);
    kDimNum = INVARIANT_K_PARTITIONS;
}
```

关键点是：

```cpp
constexpr uint64_t INVARIANT_K_PARTITIONS = 6;
```

等级 3 下，K 方向固定拆成 6 个分区。

随后统一计算：

```cpp
uint64_t splitKSize =
    RoundUp(CeilDiv(kSize, kDimNum), K_MULIT_CORE_SPLIT_BASE_SIZE);
```

然后写入 tiling：

```cpp
tilingData_.set_cubeBlockDimM(mDimNum);
tilingData_.set_cubeBlockDimK(CeilDiv(kSize, splitKSize));
tilingData_.set_multCoreSplitKSize(splitKSize);
```

这样 batch 变化时：

- M 方向可以根据 batch 数量变化
- K 分区数量保持固定
- 每个 K 分区的边界保持规则一致
- 后续 kernel 可以使用固定的归约树

这一步解决的是 host 侧的 K 分块不稳定问题。

## 5. 为什么小 batch 和大 batch 使用不同的 M tile

代码中：

```cpp
constexpr int64_t INVARIANT_SMALL_BATCH_LIMIT = 128;
constexpr uint64_t INVARIANT_LARGE_TILE_ROWS = 128;
```

等级 3 下：

```cpp
singleCoreM = bs_ <= 128
    ? AscendC::BLOCK_CUBE
    : 128;
```

原因如下：

- 小 batch 如果仍然使用 128 行 tile，容易产生大量空行或尾块
- 大 batch 使用 128 行 tile，可以保持 M 方向分块规律
- K 归约顺序固定后，M 方向只承担独立行的分配，不参与跨行归约

因此这里允许 M 分块随 batch 变化，同时固定 K 归约结构。

## 6. `prePostRowFactor` 为什么从 4 放宽到 16

在 `CalcMKSplitCoreMembasePart2Tiling()` 中：

```cpp
const int64_t maxRows = batchInvariant_ ? 16 : 4;
prePostRowFactor = std::min(prePostRowFactor, maxRows);
```

`prePostRowFactor` 表示一次在 AIV 上处理多少行的 pre/post 阶段。

等级 3 路径使用批量化的 pre/post 处理，因此允许一次处理更多行。这个设置主要影响：

- UB 中的行 tile 大小
- pre/post 循环次数
- AIV 工作分配
- workspace 使用方式

它本身不决定最终归约顺序，但必须和等级 3 kernel 的行批处理方式匹配。

## 7. `CalcVectorCoreNum()` 的工作量估计

原来 pre/post 的每行工作量使用：

```cpp
PRE_POST_ROW_WORK_SCALE = 3;
```

等级 3 使用：

```cpp
INVARIANT_PRE_POST_ROW_WORK_SCALE = 5;
```

代码：

```cpp
const uint64_t rowWorkScale =
    batchInvariant_ ? INVARIANT_PRE_POST_ROW_WORK_SCALE
                    : PRE_POST_ROW_WORK_SCALE;
```

这个值用于估计 pre/post 和 Sinkhorn 两个阶段的工作量，然后决定 AIV 核如何分配：

```cpp
prePostCoreNum_
sinkhornCoreNum_
```

等级 3 一次处理更多行，pre/post 阶段的实际工作量模型发生变化，因此需要使用不同的估计系数。它用于保持两个阶段的负载平衡，属于等级 3 tiling 的配套调整。

## 8. workspace 对齐必须和 kernel 保持一致

原代码：

```cpp
uint64_t mmLastAxisSize =
    RoundUp(tilingData_.get_hcMix(), 128);
```

等级 3 改成：

```cpp
uint64_t mmLastAxisSize =
    RoundUp(tilingData_.get_hcMix(),
            batchInvariant_ ? AscendC::BLOCK_CUBE : 128);
```

`workspaceSize2` 的布局依赖 `mmLastAxisSize`：

```cpp
workspaceSize2 = RoundUp(
    cubeBlockDimK * bs * mmLastAxisSize * sizeof(float),
    512);
```

后续 kernel 通过相同的 stride 访问 workspace。

因此这个修改让下面三者保持一致：

- host 计算的 workspace 大小
- kernel 使用的 workspace stride
- 等级 3 的 compact workspace 布局

如果 host 和 kernel 的对齐方式不同，可能产生越界访问或读取错误位置的数据。

## 9. 为什么要增加 tiling key

原有 key：

```cpp
MPMD_TILING_KEY = 0;
ORIGINAL_TILING_KEY = 1;
```

等级 3 增加偏移：

```cpp
INVARIANT_KEY_OFFSET = 2;
```

最终设置：

```cpp
context_->SetTilingKey(
    tilingKey_ + (batchInvariant_ ? INVARIANT_KEY_OFFSET : 0));
```

映射关系如下：

| 原路径 | 等级 3 路径 |
| --- | --- |
| MPMD key 0 | invariant MPMD key 2 |
| Original key 1 | invariant Original key 3 |

这样 kernel 侧可以通过不同 tiling key 选择不同模板实例。默认路径继续使用 key 0 和 key 1，等级 3 使用 key 2 和 key 3。

## 10. `op_host` 修改解决了什么

`op_host` 侧完成四项工作：

1. 读取 deterministic level 3
2. 固定等级 3 的 K 分区数量
3. 生成与等级 3 kernel 匹配的 M、行 tile 和 workspace 参数
4. 将等级 3 请求分发到独立 tiling key

它解决的是每次 batch 变化时 host 生成的计算分块不稳定问题。

最终的固定归约顺序还需要 `op_kernel` 侧配合完成。`op_host` 负责决定分块方式，`op_kernel` 负责按照固定方式执行归约。

# HC Pre `hc_pre.cpp` kernel 入口说明

## 1. kernel 入口

`hc_pre.cpp` 是 HC Pre 的 kernel 入口。它负责接收输入、输出、workspace 和 tiling 数据，并根据 tiling key 选择执行路径。

入口函数是：

```cpp
extern "C" __global__ __aicore__ void hc_pre(...)
```

开始阶段会检查 workspace：

```cpp
if (workspace == nullptr) {
    return;
}

GM_ADDR userWs = GetUserWorkspace(workspace);
if (userWs == nullptr) {
    return;
}
```

## 2. 为什么增加 `RunHcPreA3`

原来的 key 0 和 key 1 中包含重复的 Part1、Part2 调用流程。PR3B 将公共流程提取到：

```cpp
template <bool original, bool batchInvariant>
__aicore__ inline void RunHcPreA3(...)
```

这个 helper 只放在 A3 的编译分支中，因此 950PR 和 950DT 的实现保持原有逻辑。

## 3. `RunHcPreA3` 的执行流程

先读取 host 侧生成的 tiling 数据：

```cpp
GET_TILING_DATA_WITH_STRUCT(HcPreTilingData, tiling_data_in, tiling);
const HcPreTilingData *__restrict tilingData = &tiling_data_in;
```

然后执行第一阶段：

```cpp
HcPre::HcPreMembaseKSplitCorePart1<DTYPE_X, batchInvariant> op;
op.Init(x, hc_fn, userWs, tilingData, &pipe);
op.Process();
```

第一阶段读取 `x` 和 `hc_fn`，按照 M、K 分块执行矩阵乘，并把 partial matmul 结果写入 workspace。

第一阶段结束后销毁 pipe：

```cpp
pipe.Destroy();
```

第二阶段使用两个模板参数：

```cpp
TPipe pipeStage2;
HcPre::HcPreMembaseKSplitCorePart2<
    DTYPE_X,
    original,
    batchInvariant> op2;
```

`original` 表示 Original 路径，`batchInvariant` 表示是否启用等级 3 的确定性逻辑。第二阶段读取 workspace，并计算 `y`、`post`、`comb_frag` 和 `pre`。

## 4. 四个 tiling key 的映射

| Tiling key | `original` | `batchInvariant` | 含义 |
| --- | --- | --- | --- |
| 0 | `false` | `false` | 原有 MPMD 路径 |
| 1 | `true` | `false` | 原有 Original 路径 |
| 2 | `false` | `true` | 等级 3 MPMD 路径 |
| 3 | `true` | `true` | 等级 3 Original 路径 |

对应代码如下：

```cpp
if (TILING_KEY_IS(0)) {
    RunHcPreA3<false, false>(...);
} else if (TILING_KEY_IS(1)) {
    RunHcPreA3<true, false>(...);
} else if (TILING_KEY_IS(2)) {
    RunHcPreA3<false, true>(...);
} else if (TILING_KEY_IS(3)) {
    RunHcPreA3<true, true>(...);
}
```

host 侧在等级 3 下会把原始 key 加上 2，因此原有 key 0、1 分别对应等级 3 的 key 2、3。

## 5. 为什么使用模板参数

`batchInvariant` 作为模板参数传入，而不是普通运行时变量：

```cpp
template <bool original, bool batchInvariant>
```

这样编译器可以生成普通路径和确定性路径的专用 kernel。底层代码可以使用 `if constexpr` 选择不同的任务调度、归约和 inner-K 逻辑，同时避免普通路径增加运行时判断。

## 6. `hc_pre.cpp` 解决的问题

`hc_pre.cpp` 完成 kernel 入口层面的路径分发：

```text
tiling key
    ↓
original / batchInvariant
    ↓
Part1 / Part2 专用模板
```

它让等级 3 请求进入独立的 kernel 实例，同时保留 key 0 和 key 1 的原有执行逻辑。固定任务映射和固定归约顺序由 `hc_pre_m_k_split_core.h` 继续完成。
