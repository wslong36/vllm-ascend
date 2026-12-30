# HC Pre 的 `hc_pre_cube_compute.h` 变更说明

本文解读 [PR #29148](https://github.com/vllm-project/vllm-ascend/pull/29148) 中 Cube 侧的计算改动。

前面的代码已经决定当前任务处理哪一段 M 和哪一段 K，并把 partial result 写入 workspace。`hc_pre_cube_compute.h` 负责把单个 M、K tile 装入 L0，并执行具体的矩阵乘。

整体关系如下：

```text
hc_pre.cpp
    ↓ 选择 batchInvariant 模板
hc_pre_m_k_split_core.h
    ↓ 计算 M/K task 和 workspace 地址
hc_pre_cube_compute.h
    ↓ 处理单个 K tile 的 L0 加载和 MMAD
```

## 1. 增加 `batchInvariant` 模板参数

原来的类使用 `enableSquareSum` 作为模板参数。PR3B 改为：

```cpp
template <bool batchInvariant>
class HcCubeCompute
```

Part1 中同步使用：

```cpp
HcCubeCompute<batchInvariant> cubeCompute_;
```

等级 3 kernel 可以在编译期选择不同的 inner-K 和 HF32 行为。普通路径继续使用 `batchInvariant = false`。

## 2. `MmParams` 描述当前矩阵乘任务

`MmParams` 保存当前 task 的关键参数。

```cpp
struct MmParams {
    uint64_t curML1;
    uint64_t curKL1;
    uint64_t curNL1;
    uint64_t singleCoreK;
    uint64_t kGmBaseOffset;
    uint64_t nGmSize;
    uint64_t kGmSize;
    uint64_t nOutSize;
    uint64_t xWsKSize;
    bool isLastK;
    bool isFirstK;
};
```

其中：

- `curML1` 表示当前 M tile 的高度
- `curKL1` 表示当前 L1 K tile 的大小
- `singleCoreK` 表示当前 task 实际处理的 K 范围
- `kGmBaseOffset` 表示当前 K tile 在 GM 中的起点
- `isFirstK` 表示当前是否是该 task 的第一个 K tile
- `isLastK` 表示当前是否是该 task 的最后一个 K tile

`ComputeL0Pairs()` 根据这些参数决定数据装载方式和累加器关闭时机。

## 3. 原来的 inner-K 处理方式

原代码固定使用 `K_L0_SIZE`，每次循环处理两个 L0 K tile。

```cpp
for (uint64_t kL1Offset = 0;
     kL1Offset < curKL1Size;
     kL1Offset += K_L0_SIZE * 2) {
    ...
}
```

一个循环包含两组操作：

```text
第一个 inner-K tile
    Load A
    Load B
    MMAD

第二个 inner-K tile
    Load A
    Load B
    MMAD
```

这种方式可以完成矩阵乘，但内部累加粒度固定为 `K_L0_SIZE`。不同 batch 产生不同 M tile、K tile 或尾块大小时，内部累加路径可能发生变化。

## 4. 等级 3 动态选择 inner-K

PR3B 在 `ComputeL0Pairs()` 中先设置默认值：

```cpp
uint64_t innerK = K_L0_SIZE;
```

等级 3 下根据当前 M tile 高度和 K tile 是否整除选择 inner-K：

```cpp
if constexpr (batchInvariant) {
    if (mmParams.curML1 <= 32 && curKL1Size % 256 == 0) {
        innerK = 256;
    } else if (mmParams.curML1 <= 64 && curKL1Size % 128 == 0) {
        innerK = 128;
    } else if (mmParams.curML1 <= 128 && curKL1Size % 64 == 0) {
        innerK = 64;
    }
}
```

选择规律如下：

| 当前 M tile | K tile 条件 | inner-K |
| --- | --- | --- |
| `curML1 <= 32` | `curKL1Size` 是 256 的倍数 | 256 |
| `curML1 <= 64` | `curKL1Size` 是 128 的倍数 | 128 |
| `curML1 <= 128` | `curKL1Size` 是 64 的倍数 | 64 |
| 其他情况 | 继续使用默认值 | `K_L0_SIZE` |

这里有两个约束：

- inner-K 不能让 L0 A、L0 B 的输入空间超出容量
- inner-K 必须能够整齐切分当前 L1 K tile

## 5. 为什么 inner-K 会影响一致性

矩阵乘的 K 维度可以看成很多乘加操作：

```text
a0*b0 + a1*b1 + a2*b2 + ...
```

硬件会按照 inner-K tile 分段执行这些乘加。不同 inner-K 会改变中间累加的分组方式和舍入位置。

例如：

```text
inner-K = 64
(a0...a63) + (a64...a127) + ...
```

和：

```text
inner-K = 128
(a0...a127) + (a128...a255) + ...
```

中间结果的舍入位置不同。

等级 3 下，host 已经固定了 M、K 分块。这里进一步让 inner-K 由相同的 tiling 条件决定，使相同计算形状进入相同的 L0 计算粒度。

## 6. 每次循环处理两个 inner-K tile

新的循环使用：

```cpp
for (uint64_t kL1Offset = 0;
     kL1Offset < curKL1Size;
     kL1Offset += innerK * 2) {
```

第一个 tile 执行：

```cpp
LoadAToL0A(kL1Offset, innerK, ...);
LoadAToL0B(kL1Offset, innerK, ...);
MmadA2(firstKOffset, innerK, firstIsLast, mmParams);

LoadBToL0B(firstKOffset % mmParams.xWsKSize,
           innerK, ...);
MmadAB(firstKOffset, innerK, firstIsLast, mmParams);
```

如果第二个 tile 存在，就继续执行：

```cpp
uint64_t secondKL1Offset = kL1Offset + innerK;
```

随后加载第二个 A、B tile，并调用第二次 `MmadA2()` 和 `MmadAB()`。

这样 L0A、L0B 继续使用双缓冲，计算和数据搬运可以重叠。

## 7. `firstIsLast` 和 `secondIsLast`

代码根据当前 inner-K tile 是否到达当前 L1 K tile 末尾，决定是否关闭累加器：

```cpp
bool firstIsLast =
    closeAccumulator &&
    kL1Offset + innerK >= curKL1Size;
```

第二个 tile 使用：

```cpp
bool secondIsLast =
    closeAccumulator &&
    secondKL1Offset + innerK >= curKL1Size;
```

一个 K task 可能由多个 L1 K tile 组成。当前 inner-K tile 只有在确实到达当前 task 的末尾时，才可以结束当前累加。

## 8. 普通路径的 HF32 行为

普通路径对每次 `MmadAB()` 单独开启和关闭 HF32：

```cpp
if constexpr (!batchInvariant) {
    AscendC::SetHF32Mode(1);
}

MmadAB(firstKOffset, innerK, firstIsLast, mmParams);

if constexpr (!batchInvariant) {
    AscendC::SetHF32Mode(0);
}
```

这保留了原来的默认行为。

## 9. 等级 3 的 HF32 行为

等级 3 在进入 `ComputeL0Pairs()` 后开启 HF32：

```cpp
if constexpr (batchInvariant) {
    AscendC::SetHF32Mode(1);
}
```

连续处理当前函数中的 inner-K pair，函数结束时再关闭：

```cpp
if constexpr (batchInvariant) {
    AscendC::SetHF32Mode(0);
}
```

执行范围变成：

```text
开启 HF32
    ↓
inner-K tile 0
    ↓
inner-K tile 1
    ↓
更多 inner-K tile
    ↓
关闭 HF32
```

这样等级 3 的整个 inner-K 处理区间具有一致的 HF32 状态，减少 tile 之间反复切换带来的行为差异。

## 10. 数据搬运和 MMAD 的同步

每次加载 L0 A 或 L0 B 之前，都要等待对应的 MTE1 事件：

```cpp
WaitFlag<HardEvent::M_MTE1>(...);
```

计算完成后设置下一次可用事件：

```cpp
SetFlag<HardEvent::M_MTE1>(...);
```

这套同步配合 L1 到 L0 的数据搬运、L0A 和 L0B 双缓冲以及 MMAD 计算，保证数据不会在计算完成前被覆盖。

等级 3 主要改变 inner-K 和 HF32 状态。双缓冲和硬件事件同步机制继续沿用原有实现。

## 11. 这个文件解决的问题

`hc_pre_cube_compute.h` 解决的是单个 K 分区内部的计算粒度问题。

它完成四项工作：

1. 根据 M、K tile 选择稳定的 inner-K
2. 使用相同 inner-K 装载 L0 A 和 L0 B
3. 让等级 3 的 HF32 状态覆盖整个 inner-K 处理区间
4. 保持最后一个 K tile 的累加关闭逻辑正确

三层代码配合后的关系如下：

```text
op_host
    固定 M/K 分区和 tiling key
        ↓
hc_pre.cpp
    选择 batchInvariant 模板
        ↓
hc_pre_m_k_split_core.h
    固定 task 映射和跨分区归约
        ↓
hc_pre_cube_compute.h
    固定 inner-K 和 L0 矩阵乘行为
```

`hc_pre_m_k_split_core.h` 解决 task 和归约层面的稳定性，`hc_pre_cube_compute.h` 解决单个矩阵乘 tile 内部的计算粒度和数值模式。
