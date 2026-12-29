# PR29019 HC Pre A3 双缓冲同步说明

![PR29019 HC Pre 同步时序图](images/pr29019_sync_explainer.png)

## 修改背景

HC Pre A3 使用 AIV 和 AIC 协同处理。AIV 通过 MTE3 将 FP32 cast 结果写入双缓冲 workspace，AIC 通过 MTE2 将 workspace 数据搬运到 L1 并执行 Cube 计算。

相关代码位于 `csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h`。

AIC 读取 workspace 的代码路径最终进入 `CopyInA1()`：

```cpp
DataCopy(al1Local, aGlobal, nd2nzParams);
```

这是 workspace 到 L1 的 MTE2 读取。

## 原来的问题

原来的 AIC 到 AIV 释放信号使用 `PIPE_FIX`：

```cpp
CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(
    SYNC_AIC_TO_AIV_FLAG
);
```

但 `hc_pre_cube_compute.h` 中只有最后一个 K tile 会执行：

```cpp
if (mmParams.isLastK) {
    Fixp(workspaceGlobalA2, workspaceGlobalAB, mmParams);
}
```

中间 K tile 没有 FIX transfer。因而 `PIPE_FIX` 信号不能直接证明 MTE2 已经完成 workspace 读取，AIV 可能在 AIC 仍然读取时覆盖同一个双缓冲槽位。

这会污染后续计算输入，并表现为 `y`、`post` 或 `comb_frag` 的间歇性变化。

## 修改后的行为

PR29019 将信号改为：

```cpp
CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(
    SYNC_AIC_TO_AIV_FLAG
);
```

释放信号与真实的 workspace 读取管线对齐：

```text
AIC MTE2 读取完成
        ↓
PIPE_MTE2 释放信号
        ↓
AIV 才能通过 MTE3 复用 workspace
```

因此同一槽位满足先读后写，消除了这条 workspace 覆盖竞态。

启动时的两个信号也使用 `PIPE_MTE2`，它们只是双缓冲两个空槽位的初始化令牌。

## 修改边界

本修改只涉及 A3 HC Pre 的三处 AIC 到 AIV 释放信号。

- 不改变 tiling 策略
- 不改变计算公式
- 不改变算子接口
- 不改变 HC Post
- AIV 到 AIC 的反向通知仍使用 `PIPE_MTE3`
- K reduction 顺序属于后续 PR3B

图中的第 `i` 轮和第 `i+2` 轮是槽位复用的代码路径示意，省略了槽位 1、预取和其他核内事件。
