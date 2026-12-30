# PR29019 评审说明：HC Pre A3 workspace 复用竞态修复

![PR29019 HC Pre 同步时序图](images/pr29019_sync_explainer.png)

## 评审结论

PR29019 修复的是 HC Pre A3 中 AIC 与 AIV 复用 FP32 cast workspace 时的跨核同步问题。

原代码在每个 K tile 结束后使用 `PIPE_FIX` 发送 `SYNC_AIC_TO_AIV_FLAG`。HC Pre 当前真正需要保护的资源是 AIC 通过 MTE2 从 GM workspace 读取的输入 buffer。中间 K tile 没有执行 `Fixp()`，因此 `PIPE_FIX` 无法为这次 MTE2 读取建立完成保证。AIV 可能在 AIC 仍然读取时覆盖同一双缓冲槽位。

修复将三处 AIC 到 AIV 的释放信号改为 `PIPE_MTE2`。修改后，释放信号与 GM → L1 的真实读取管线对齐，AIV 只有在 MTE2 读取完成后才能复用 workspace。

这个修复不改变算子接口、tiling、计算公式或 `Fixp()` 本身的逻辑。

## 1. HC Pre 的数据流

HC Pre 的 A3 路径同时使用 AIV 和 AIC。

```text
AIV
  读取 x
  Cast 到 FP32
  通过 MTE3 写入 xCastFp32WsGm 双缓冲
        |
        | SYNC_AIV_TO_AIC_FLAG
        v
AIC
  通过 MTE2 读取 xCastFp32WsGm 到 L1
  Cube 执行矩阵计算
  释放 xCastFp32WsGm 槽位
        |
        | SYNC_AIC_TO_AIV_FLAG
        v
AIV
  复用对应的 xCastFp32WsGm 槽位
```

双缓冲的复用关系可以表示为：

```text
第 i 轮写槽 0 → 第 i+1 轮写槽 1 → 第 i+2 轮再次写槽 0
```

因此，第 `i` 轮的 AIC 读取和第 `i+2` 轮的 AIV 写入可能访问同一槽位。

## 2. 原代码中的同步点

原代码在 `csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h` 中使用：

```cpp
cubeCompute_.ComputeDecode(...);

CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(
    SYNC_AIC_TO_AIV_FLAG
);
```

同一个 flag 在启动阶段还会发送两次，用于初始化双缓冲的两个空闲槽位。

```cpp
CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_TO_AIV_FLAG);
CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_TO_AIV_FLAG);
```

AIV 侧对应的等待是：

```cpp
CrossCoreWaitFlag(SYNC_AIC_TO_AIV_FLAG);
```

`SYNC_MODE2` 表示 AIC 与 AIV 的核间同步。`PIPE_FIX` 或 `PIPE_MTE2` 指定发送信号关联的流水线类型。

Ascend C 对流水线的定义如下：

- `PIPE_MTE2` 负责 GM → L1 / UB 的搬运
- `PIPE_MTE3` 负责 UB → GM 的搬运
- `PIPE_FIX` 负责 L0C → GM / L1 的搬运

参考 [Ascend C 流水线说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=68) 和 [CrossCoreSetFlag API](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0273.html)。

## 3. 问题的代码因果链

### 3.1 workspace 的实际读取是 MTE2

`csrc/moe/hc_pre/op_kernel/hc_pre_cube_compute.h` 中的 `CopyInA1()` 执行：

```cpp
DataCopy(al1Local, aGlobal, nd2nzParams);
```

这里的 `aGlobal` 指向 `xCastFp32WsGm`，数据从 GM 搬运到 L1，属于 MTE2 读取。

### 3.2 只有最后一个 K tile 执行 Fixp

同一个 `ComputeDecode()` 的结尾是：

```cpp
if (mmParams.isLastK) {
    Fixp(workspaceGlobalA2, workspaceGlobalAB, mmParams);
}
```

执行路径因此分成两类：

```text
中间 K tile
  MTE2 读取 xCast workspace
  Cube 计算
  没有 Fixp

最后 K tile
  MTE2 读取 xCast workspace
  Cube 计算
  Fixp 写 workspaceGlobalA2 / workspaceGlobalAB
```

### 3.3 `PIPE_FIX` 的依赖与中间 K tile 不匹配

`PIPE_FIX` 适合表示 FIX 写回完成后通知下游。HC Pre 的中间 K tile 没有 FIX transfer，但仍然在 `ComputeDecode()` 后发送 `PIPE_FIX` 释放信号。

这使得信号无法直接证明 MTE2 已经读完 `xCastFp32WsGm`：

```text
AIC · MTE2 仍在读取槽位 0
        |
        | PIPE_FIX 释放信号被接收
        v
AIV · MTE3 开始覆盖槽位 0
```

随后 AIC 可能读到被 AIV 改写的数据，影响 `y`、`post` 或 `comb_frag`。

这里的“提前放行”表示同步信号绑定的流水线不能覆盖当前真实的 MTE2 依赖。它不表示 `PIPE_FIX` 在所有算子中都错误。

## 4. 为什么原作者可能选择 `PIPE_FIX`

当前代码历史中没有找到原作者针对这三处信号的专门设计说明。基于代码结构和 Ascend C 常见写法，可以做出以下工程推断：

1. AIC/AIV 常见模式是 AIC 完成 Cube 和 Fixpipe 写回后使用 `PIPE_FIX` 通知 AIV。
2. `ComputeDecode()` 从函数名上看像一个完整的 AIC 处理阶段。
3. 释放信号紧跟在 `ComputeDecode()` 后面，容易被理解为“整个 AIC 阶段完成”。
4. 后续引入按 K tile 的双缓冲 cast workspace 复用后，实际需要保护的对象变成了 MTE2 读取，但同步信号类型没有同步调整。

因此，更准确的判断是同步语义随着代码演进发生了偏移：调用位置仍然合理，流水线类型已经不再匹配真实的 buffer 依赖。

## 5. 修复方案

PR29019 将每个 K tile 的释放信号改为：

```cpp
CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(
    SYNC_AIC_TO_AIV_FLAG
);
```

启动阶段的两个双缓冲令牌也改为 `PIPE_MTE2`：

```cpp
CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_AIC_TO_AIV_FLAG);
CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_AIC_TO_AIV_FLAG);
```

修复后的依赖关系是：

```text
AIC · MTE2 读取 xCast workspace 完成
        |
        v
AIC · PIPE_MTE2 释放信号
        |
        v
AIV · MTE3 复用 xCast workspace
```

## 6. 为什么不会影响原来的 `Fixp()`

PR29019 没有修改以下代码：

```cpp
if (mmParams.isLastK) {
    Fixp(workspaceGlobalA2, workspaceGlobalAB, mmParams);
}
```

`Fixp()` 仍然只在最后一个 K tile 执行，仍然写入 `workspaceGlobalA2` 和 `workspaceGlobalAB`。

释放信号保护的是另一块 buffer：

```text
xCastFp32WsGm
```

两者职责不同：

```text
xCastFp32WsGm
  由 AIV 写入
  由 AIC 通过 MTE2 读取
  读取完成后允许复用

workspaceGlobalA2 / workspaceGlobalAB
  由 Cube / Fixp 写入
  由后续 HC Pre 阶段使用
```

因此，`PIPE_MTE2` 释放的是 cast 输入 buffer 的复用许可，并没有改变 `Fixp()` 的计算或输出写回逻辑。

## 7. 为什么这是正确性修复

这个问题首先表现为固定输入的重复运行结果不稳定，而不是稳定的公式错误。

历史压力测试使用旧 kernel 在 4 张 Ascend A3 卡上进行：

```text
每张卡 5000 组
每组重复调用 100 次
```

旧 kernel 的失败组数为：

```text
1、47、10、2
```

使用修复后的 kernel，在相同历史输入和压力测试条件下，4 张卡均为 0 失败组。

此外，修复包通过了 61 个 HC Pre v2/v3 用例。PR 中没有对性能做正向承诺，同卡 A/B/B/A 测试没有观察到一致性回归。

## 8. 修改边界

本 PR 只修改 A3 HC Pre 的三处 AIC → AIV 释放信号：

- 每个 K tile 循环中的一处释放信号
- 双缓冲初始化阶段的两处信号

本 PR 保持以下内容不变：

- 算子输入输出接口
- tiling 策略
- Cube 计算公式
- `Fixp()` 调用和输出 buffer
- AIV → AIC 的 `PIPE_MTE3` 反向通知
- HC Post
- arch35 路径

K 分片和 K reduction 顺序引起的 batch 一致性差异属于后续 PR3B 的范围。

## 9. 评审建议

评审时建议重点确认以下四点：

1. `xCastFp32WsGm` 的实际读取操作是 MTE2。
2. `Fixp()` 只在 `isLastK` 条件成立时执行。
3. `SYNC_AIC_TO_AIV_FLAG` 保护的是 cast workspace 复用，而不是 Fixp 输出 buffer。
4. 修改只替换 pipeline tag，没有改变算子接口和计算逻辑。

## 10. 结论

PR29019 将 AIC → AIV 的释放信号从 `PIPE_FIX` 调整为 `PIPE_MTE2`，使同步信号与真实的 GM → L1 workspace 读取对齐。

修复前，中间 K tile 的 `PIPE_FIX` 信号无法证明 MTE2 已经读完，双缓冲复用存在覆盖竞态。修复后，AIV 只有在 MTE2 读取完成后才获得复用许可，保证了同一 workspace 槽位的先读后写关系。
