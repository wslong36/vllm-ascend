# hc_pre_m_k_split_core.h 代码讲解

本文按四个问题理解 `hc_pre_m_k_split_core.h` 的实现。

## 先看总流程

可以把它理解成一条流水线：
```text
输入 x
  ↓
AIV 做类型转换，准备 FP32 数据
  ↓ CrossCoreSetFlag
AIC 做 Cube MatMul，得到 partial 结果
  ↓ 写入 workspace
AIV 读取 partial，做归约和后处理
  ↓
输出 y / post / combFrag
```

- **AIC** 负责矩阵乘法
- **AIV** 负责数据转换、归约和后处理
- **workspace** 是 AIC 和 AIV 之间共享的中间结果区
- **partial** 表示只使用一部分 K 数据算出的中间结果

---

## 图一，M/K task 如何分配

![任务分配图](../images/hc_pre_m_k_task_mapping.png)

假设输入被拆成 M 方向和 K 方向：
```text
                 K 分区
          k0       k1       k2
       ┌────────┬────────┬────────┐
m0     │ task 0 │ task 1 │ task 2 │
       ├────────┼────────┼────────┤
m1     │ task 3 │ task 4 │ task 5 │
       └────────┴────────┴────────┘
```

代码通过下面两个公式定位 task：
```cpp
mBlkDimIdx = curBlockIdx / tilingData->cubeBlockDimK;
kBlkDimIdx = curBlockIdx % tilingData->cubeBlockDimK;
```

它们分别回答两个问题：

- 当前 task 负责哪几行 M
- 当前 task 负责哪一段 K

默认路径中：
```cpp
GetMkBlockInfo(core, ...);
```

一个 core 直接拿一个 task。

等级 3 中：
```cpp
uint64_t tasks =
    tilingData->cubeBlockDimM * tilingData->cubeBlockDimK;

for (uint64_t task = core;
     task < tasks;
     task += tilingData->cubeCoreNum) {
    GetMkBlockInfo(task, ...);
}
```

所有 M×K task 被明确编号，然后按固定步长遍历。这样 `task` 和 `kBlkDimIdx` 的对应关系更加稳定。

---

## 图二，workspace 如何摆放

![workspace 布局图](../images/hc_pre_m_k_workspace_layout.png)

`N_SIZE` 是 24 个 float。

默认路径：
```text
24 个有效 float + 104 个 padding = 128 个 float
```
```text
[有效数据 24][padding................................................................]  stride = 128
```

等级 3：
```text
24 个有效 float + 8 个 padding = 32 个 float
```
```text
[有效数据 24][padding  ]  stride = 32
```

对应代码：
```cpp
mmOuterInnerSize_ = CeilAlign(
    N_SIZE,
    batchInvariant ? BLOCK_CUBE
                   : MM_CACHE_LINE_BYTES / sizeof(float));
```

这个值会同时用于：
```cpp
mmOutFp32BufSize_ = bs * mmOuterInnerSize_;
mmParams.nOutSize = mmOuterInnerSize_;
mmOutFp32WsGm[
    kBlkDimIdx_ * mmOutFp32BufSize_
    + mGmOffset * mmOuterInnerSize_];
```

也就是说，同一个 stride 同时决定：

- workspace 每行分配多大空间
- AIC 写一行结果时走多远
- AIV 读取这一行时走多远

如果这三个地方不一致，就会出现读取错位。等级 3 使用 32 的紧凑布局，和新的 kernel 路径保持一致。

---

## 图三，四份 partial 如何归约

![归约树图](../images/hc_pre_m_k_reduction_tree.png)

假设有四份中间结果：
```text
p0   p1   p2   p3
```

默认路径的加法顺序接近：
```text
(((p0 + p1) + p2) + p3)
```

等级 3 改成：
```text
(p0 + p1) + (p2 + p3)
```

代码对应：
```cpp
Add(output, input, input[rowFactorAlign], ...);
Add(rowBrcbLocal0,
    input[2 * rowFactorAlign],
    input[3 * rowFactorAlign], ...);

PipeBarrier<PIPE_V>();

Add(output, output, rowBrcbLocal0, ...);
```

这样先固定相邻 lane 的配对关系，再进行第二层相加。

浮点加法存在下面的问题：
```text
(a + b) + c  可能不等于  a + (b + c)
```

所以归约树变化后，结果的最后几位可能变化。等级 3 固定归约树，就是为了让每次 batch 变化时都按照相同顺序相加。

---

## 图四，AIC 和 AIV 怎么配合

![AIC/AIV 时序图](../images/hc_pre_m_k_aic_aiv_flow.png)

一次 task 的执行可以看成下面的接力：
```text
AIV
  读取 x
  转成 FP32
      │
      └── CrossCoreSetFlag
              │
              ▼
AIC
  读取转换后的数据
  执行 Cube MatMul
  写入 mmOutFp32 workspace
      │
      └── CrossCoreSetFlag
              │
              ▼
AIV
  等待 AIC 完成
  读取 partial
  做归约、归一化和后处理
```

代码中的：
```cpp
CrossCoreWaitFlag(...)
CrossCoreSetFlag(...)
```

可以理解成设备上的交通信号灯。

- AIV 没准备好，AIC 不能开始
- AIC 没写完，AIV 不能读取
- 两边通过 flag 保证数据不会被提前读取

---

## 这份头文件具体改了什么

### 1. 增加 `batchInvariant` 模板参数
```cpp
template <typename T, bool batchInvariant = false>
class HcPreMembaseKSplitCorePart1;
```
```cpp
template <typename T, bool useOriginal, bool batchInvariant = false>
class HcPreMembaseKSplitCorePart2;
```

默认值是 `false`，所以旧路径继续使用原来的模板实例。等级 3 使用 `true`，进入固定布局和固定归约逻辑。

### 2. 让 Cube compute 也感知等级 3
```cpp
HcCubeCompute<batchInvariant> cubeCompute_;
```

这样 Cube 侧可以选择与等级 3 tiling key 匹配的实现。

### 3. 统一 workspace stride

`mmOuterInnerSize_` 和 `mmLastAxisSize` 都根据 `batchInvariant` 选择对齐方式，避免 Part1 和 Part2 使用不同的 workspace 解释方式。

### 4. 固定 M/K task 遍历

等级 3 显式遍历：
```cpp
cubeBlockDimM * cubeBlockDimK
```

并使用：
```cpp
task += cubeCoreNum
```

让 task 到 K 分区的映射更加稳定。

### 5. 固定行归约树

等级 3 下，`ReduceCompactRows()` 使用成对归约，保持浮点加法顺序稳定。

## 一句话总结

这个文件做的事情可以概括为：
```text
默认路径
动态分块 + 原有 workspace + 原有归约顺序

等级 3
固定 task 映射 + 紧凑 workspace + 固定归约树
```

当前环境没有安装 draw.io 32.4.1，所以新增四张图先保存为实际 PNG 图片。
