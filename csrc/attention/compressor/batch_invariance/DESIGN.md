# 为什么同一条请求换个批次，Compressor 的结果会变？

[返回方案概览](README.md) · [PR #27908](https://github.com/vllm-project/vllm-ascend/pull/27908) · [修改前后对照](https://github.com/wslong36/vllm-ascend/compare/19188e3d418a3d6d8e03f72ac05d106a33efc4d5...629a4699f6ba0093ef57673ddd9d2064e5380c25)

把一条请求从单独运行换到 64 条请求的首位，保持它的输入、权重、起始位置和初始缓存完全相同。我们希望它的有效压缩输出和更新后的状态都逐字节相等。**同一个 batch 跑两次能复现，仍然可能过不了这个测试。** 因为换了 batch，内核可以合法地换一种分核方式。

原实现把两件事绑定了起来。哪个核负责输出通道，也决定了该通道先累加哪一段输入。方案 B 允许内核继续调整分工，只在确定性等级为 3 时统一从第一个 K 块开始。下面以 A3 的原生 TND 性能模板为例，跟踪一个输出通道，直到它的结果写入缓存。

## 1. 先看失败现场

早期 A3 对照实验设置了 Level 3。每条请求的隐藏维度为 4096，从位置 2016 开始处理 32 个 token，到达长度 2048。逐元素比较 BS=1 和 BS=64 中第 0 条请求，得到下表。每个单元格依次列出 **BF16 有效输出不同的元素数 / FP32 状态不同的元素数**。

| 压缩比 | 输出维度 D | 原实现 | 早期固定 K 顺序版本 |
| --- | --- | ---: | ---: |
| 4 | 128 | 1 / 13,068 | 该单点未留存配对日志 |
| 4 | 512 | 1 / 56,137 | 0 / 0 |
| 128 | 512 | 1 / 28,041 | 0 / 0 |

还有一个容易漏掉的情况。压缩比为 4、D 为 512、从位置 20464 处理 16 个 token 时，原实现的 4 行有效输出全部相同，状态却有 **28,100** 个元素不同。固定顺序版本两项均为 0。只检查当前输出会把原实现判成通过。

> **数据来源和限制**　表中数据来自早期 `native_probe.py` 的原版和候选版日志，计数使用 `(x != y).sum()`。历史基线 `776e6be4` 与本 PR 基线 `19188e3d` 的 Compressor 目录具有相同的 Git 树 `8211712a`。候选版直接使用 `h + k`。这些记录支持固定顺序这个思路，未验证本 PR 新增的 Level 3 传递逻辑。第 6 节说明怎样验收当前提交。

## 2. 跟踪输出通道 64

以固定 token、固定投影分支的一行计算为例。KV 和 Gate 都要计算点积。以 KV 为例，输出通道 `d` 的数学结果是 `sum(X[t, j] × Wkv[d, j])`，其中 `j` 从 0 到 4095。**D 维决定算哪几个输出，K 维决定每个输出要累加哪些乘积。** 源码把 K 维长度命名为 `hSize`。

![通道 64 在两种分核下分别由组内核 4 和 1 负责。原实现从 K4 和 K1 起步，Level 3 都从 K0 起步。](k-order.png)

### 从 batch 算到 D 分块

[Host 选择模板和初始块大小](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_host/arch32/compressor_tiling.cpp#L191-L254) 后，[设备入口](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_kernel_perf.h#L179-L215) 依次执行 `SetBaseSize()` 和 `CalcSplitCoreInfo()`。先看 [SetBaseSize 的判断](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_kernel_perf.h#L265-L331)，下面只摘出与 D 分块有关的语句。

```cpp
mSize += bSeqUsed;  // 对各请求求和
// ...
constInfo.dBaseSize = 64;
uint32_t dBaseBlockNum = constInfo.headDim / constInfo.dBaseSize;
if (sameSeqUsed && mSize <= (constInfo.mBaseSize * (aiCoreNum / dBaseBlockNum))) {
    // D = 128 时，候选 dBaseBlockNum 为 8
    // ...
    if (aiCoreNum >= dBaseBlockNum) {
        constInfo.dBaseSize = constInfo.headDim / dBaseBlockNum;
        // ...
    }
}
```

图 1 采用压缩比 4、`coff = 2`、D = 128、等长 32 token，**假设可用 Cube 核数为 24**，便于手算。这是满足源码条件的示例，未从历史日志反推硬件核数。

- 初始 `mBaseSize = 128`，每核 64 列，初始 D 块数为 `128 / 64 = 2`。判断阈值为 `128 × (24 / 2) = 1536` 个 token。
- BS=1 时，`mSize = 32`，满足阈值且核数足够。D 改分 8 块，每核 16 列。
- BS=64 时，`mSize = 2048`，超过阈值。D 保持 2 块，每核 64 列。

所以，**触发变化的是分块条件**。如果请求不等长、可用核数不同，或两批工作量落在阈值同侧，换 batch 未必会改变 D 分块。

### 从 D 分块算到 K 起点

[CalcSplitCoreInfo](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_kernel_perf.h#L465-L475) 给出通道归属，[旧版 ComputeMm1](https://github.com/wslong36/vllm-ascend/blob/19188e3d418a3d6d8e03f72ac05d106a33efc4d5/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L331-L350) 使用同一个组内核编号计算 K 起点。

```cpp
// CalcSplitCoreInfo
constInfo.dBasicBlockNum = constInfo.headDim / constInfo.dBaseSize;
constInfo.dIdx = (constInfo.aiCoreIdx % constInfo.dBasicBlockNum) * constInfo.dBaseSize;

// 旧版 ComputeMm1
uint32_t hIdxStart = (constInfo_.aiCoreIdx % constInfo_.dBasicBlockNum) * K_L1_BASE;
// 在 h、k 两层循环内
uint32_t hIdx = (h + k + hIdxStart) % hSize;
```

用 `r` 表示组内核编号。一个核负责从 `dIdx` 开始的连续输出通道，因此通道 64 所在的 `r = floor(64 / dBaseSize)`。这里的 64 从 0 开始编号。

| 批次 | 组内核 r | 负责的通道 | 原 K 起点 | 第一段输入下标 |
| --- | ---: | --- | ---: | --- |
| BS=1 | 4 | 64–79 | 4 × 256 = 1024 | 1024–1279 |
| BS=64 | 1 | 64–127 | 1 × 256 = 256 | 256–511 |

两次都算了相同的 4096 项。取模让访问到末尾后绕回开头，故每个块都出现一次。**问题出在次序。** 例如通道 0 在这两种分块下都落在组内核 0，单看它就找不到这个差异。

## 3. 为什么访存顺序会影响数值？

如果只改变预取顺序，之后再按统一顺序运算，结果可以保持一致。在这里，[X 和两套权重的地址](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L223-L249) 都直接加上了 `hIdx`。再往下看 [ComputeMm1 的内层循环](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L343-L393)，搬到 L1 的这块数据随即被送进矩阵乘加。

```cpp
CopyXGmToL1(info, xL1Tensor, hIdx, K_L1_BASE);
// ...
CopyWeightGmToL1(wL1Tensor, hIdx, K_L1_BASE, coffId);
// ...
for (uint32_t kL0 = 0; kL0 < K_L1_BASE; kL0 += K_L0_BASE) {
    // 从这对 L1 块按 kL0 取数
    // ...
    bool isInitL0C = isFirst && (kL0 == 0);
    MatrixMmad(cL0Tensor, aL0Tensor, bL0Tensor, actMDealSize, nDealSize, K_L0_BASE, isInitL0C);
    // ...
}
```

每个 256 列的 L1 块分两次处理，每次 128 列。对给定的输出块，只有第一次乘加初始化 [FP32 累加缓冲区](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L50-L54)。[MatrixMmad](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L289-L299) 把 `isInitL0C` 传给 `cmatrixInitVal`，后续乘加继续使用前面的结果，最后才由 `CopyOutMm1Res` 写出。因此，先取 K4 还是先取 K1，确实改变了进入同一累加器的顺序。

### 一个能手算的舍入例子

只保留三个非零块。设 K1 贡献 `+2²⁴`，K2 贡献 `+1`，K4 贡献 `−2²⁴`。图中每一步都用 FP32 加法，按最近值舍入，中点取偶。这是展示舍入原理的简化计算，未模拟 Cube 指令内部的归约树。

![原顺序先抵消大数可得到 1，先加小数则舍入后得到 0。统一从 K0 开始时两个批次都得到 0。](fp32-rounding.png)

在 16,777,216 这个位置，下一个更大的 FP32 数是 16,777,218。加 1 恰好落在中点，舍入后仍为 16,777,216。若先让两个大数抵消，最后的 1 就能保住。**精确数学和为 1，修复后两批却都得到 0**。这个例子说明批次一致性保证的是相同的舍入路径，精度仍需单独评估。

### 为什么一定要查状态？

[向量计算](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_vec_perf.h#L972-L1006) 分别处理 Score 与 KV 的投影结果，并传入 `stateCacheGm_`。[SaveState 和 WriteToCacheState](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_vec_perf.h#L802-L850) 按页表回写，后续计算可通过 [ReadFromCacheState](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_vec_perf.h#L774-L800) 取回历史值。FP32 的微小差异可能在最终转为 BF16 时消失，也可能留在缓存里，影响后续 token。即使某步没有产出新的压缩行，也要比较更新后的状态。

## 4. 方案 B 如何把 Level 3 送到乘加循环？

[初始化入口](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/vllm_ascend/batch_invariant.py#L205-L227) 检查 `VLLM_BATCH_INVARIANT` 和可用实现，成功时调用的配置函数会 [设置确定性等级 3](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/vllm_ascend/batch_invariant.py#L132-L147)。算子以 Host Tiling 实际读到的等级为准。因此外部调用者直接设为 3 也生效，单独设置环境变量却未完成初始化则不能保证生效。

| 位置 | 关键代码 | 作用 |
| --- | --- | --- |
| [Host Tiling](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_host/arch32/compressor_tiling.cpp#L1015-L1022) | `context->GetDeterministicLevel() == BATCH_CONSISTENCY_LEVEL` | 常量为 3，把比较结果写入 `baseParams.batchInvariant` |
| [TilingData](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_tiling_data.h#L45-L52) | `uint32_t batchInvariant = 0;` | 将这个值随已有的分块参数传到设备 |
| [ConstInfo](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_comm.h#L211-L217) | `bool batchInvariant = false;` | 设备端保存布尔标志 |
| [InitTilingData](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_kernel_perf.h#L241-L250) | `constInfo.batchInvariant = tilingData_->baseParams.batchInvariant;` | 初始化后传给 [Cube 计算块](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L123-L130) |
| [ComputeMm1](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L331-L351) | `constInfo_.batchInvariant ? 0 : …` | 仅在进入循环前选择一次起点 |

最终修改集中在下面的 `hIdxStart`。其余循环仍按原来的步长执行。无需给 Torch Schema 或 ACLNN 增加调用参数。

```cpp
const uint32_t hIdxStart = constInfo_.batchInvariant
    ? 0
    : (constInfo_.aiCoreIdx % constInfo_.dBasicBlockNum) * K_L1_BASE;

for (uint32_t h = 0; h < hSize; h += K_SIZE) {
    for (uint32_t k = 0; k < K_SIZE; k += K_L1_BASE) {
        // ...
        uint32_t hIdx = (h + k + hIdxStart) % hSize;
        // 后续搬运、乘加和写出不变
    }
}
```

## 5. 为什么固定起点就消除了这处差异？

把所有 L1 搬运按执行次序编号为 `p = 0, 1, …, H/256 − 1`，记 `H = hSize`。由于外层步长为 512，内层依次取 0 和 256，故第 p 次的 `h + k = 256 × p`。

| 路径 | 第 p 次的输入偏移 | 是否依赖组内核编号 r |
| --- | --- | --- |
| 原实现，或新实现非 Level 3 | `(256 × p + 256 × r) % H` | 是 |
| 新实现 Level 3 | `(256 × p) % H = 256 × p` | 否 |

等号成立的关键是 [Host 要求 H 按 512 对齐](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_host/arch32/compressor_tiling.cpp#L806-L810)。最后一轮有 `h = H − 512`、`k = 256`，所以最大偏移只有 `H − 256`。这也解释了为什么[早期在循环内判断的写法](https://github.com/wslong36/vllm-ascend/commit/629a4699f6ba0093ef57673ddd9d2064e5380c25)与现在的写法在合法形状下等价。

回到图 1，Level 3 下两批第 p 次都读取同一段输入和权重，块内也都先处理前 128 列，再处理后 128 列。假设两次的块内计算和舍入规则相同，那么首块从相同初值开始，每一步又在相同的累加值上做相同的乘加，最终投影结果就相同。这个推导消除了 **组内核编号引起的 K 顺序差异**。向量后处理、缓存读写和整网其他算子要另外验证。

**代价**是多个核可能同时读取相同的 K 块。当前循环保留取模，也不能仅凭少了一次循环内判断就推断更快。需要在同一设备上分别测量 prefill 和 decode。

## 6. 如何验收当前 PR？

在 A3 上分别使用 [基线 19188e3d](https://github.com/wslong36/vllm-ascend/tree/19188e3d418a3d6d8e03f72ac05d106a33efc4d5) 和 [实现 629a4699](https://github.com/wslong36/vllm-ascend/tree/629a4699f6ba0093ef57673ddd9d2064e5380c25) 干净构建并加载对应的原生算子包。两边都使用实现提交中的[同一份回归测试](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/tests/e2e/pull_request/two_card/ops/test_compressor_batch_invariance.py#L12-L74)。基线没有此文件，做对照时可将测试单独放在仓库外执行。确认进程实际加载了相应版本的扩展和算子库。

```bash
pytest -q tests/e2e/pull_request/two_card/ops/test_compressor_batch_invariance.py
```

上述命令在实现仓库根目录运行。测试固定随机种子 137，直接设置 Level 3，结束后恢复原等级。第 0 条请求复用同一组输入和权重，两个批次分别从初始缓存克隆，避免先运行的请求污染第二次结果。起点为 224，本轮处理 32 个 token，和第 1 节的历史测点不同。

```python
rows = (start + tokens) // ratio - start // ratio
return out[:rows].cpu(), state[:pages].cpu()
```

压缩比 4 对应 `256 // 4 − 224 // 4 = 8` 行，压缩比 128 对应 1 行。只取第 0 条请求的有效行，排除未使用的输出空间。状态则比较该请求的全部 4 页。[两条断言](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/tests/e2e/pull_request/two_card/ops/test_compressor_batch_invariance.py#L61-L74) 将张量视为字节序列，任意一个字节不同都会失败。

```python
assert torch.equal(single.view(torch.uint8), batched.view(torch.uint8))
assert torch.equal(single_state.view(torch.uint8), batched_state.view(torch.uint8))
```

| 检查 | 比较对象 | 判断依据 |
| --- | --- | --- |
| 旧版复现 | 同一旧版，Level 3，BS=1 与 BS=64 | 若没有复现，先核对实际模板、核数、两边的 `dBaseSize` 及目标通道的 `hIdxStart` |
| 新版回归 | 同一新版，Level 3，BS=1 与 BS=64 | 三种形状的两条断言都通过。若仍有差异，分别检查投影写出、状态回写和向量后处理 |
| 默认路径兼容 | 非 Level 3 下，固定同一批次，旧版与新版对照 | 检查原错峰路径的输出和状态是否保持一致。此项需单独运行 |
| 历史状态传播 | 相同初始状态，分别连续推进两个批次 | 逐步检查有效输出和状态，覆盖没有新压缩行的 decode 步 |

已核对代码中的索引关系和早期设备记录。**当前提交的 A3 测试结果仍需实测确认。** 本文只讨论 [arch32 性能模板](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/compressor.cpp#L66-L77)，不覆盖 BSH 小形状的 FULL_LOAD、arch35 和独立 LoRA 投影。整网验收还需比较不同批次下逐 token 的 ID 和 FP32 logprob。
