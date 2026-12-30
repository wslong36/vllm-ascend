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
