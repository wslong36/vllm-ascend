# Ascend A3 上 Compressor 的批次一致性方案

**[图解与源码详解](DESIGN.md)**　跟踪输出通道 64，查看两种分核下的 K 块顺序、FP32 舍入示例和 A3 对照实验。

同一条请求单独推理和加入大批次推理时，即使输入、权重和初始缓存完全相同，Compressor 也可能写出不同的 FP32 状态。方案 B 复用 CANN 确定性等级 3，让投影计算始终从 K 维的第一个分块开始累加。其他等级保留原有的错峰访存策略。

本文对应 [PR #27908](https://github.com/vllm-project/vllm-ascend/pull/27908) 的 [实现版本 629a4699](https://github.com/wslong36/vllm-ascend/tree/629a4699f6ba0093ef57673ddd9d2064e5380c25)。本分支仅提供设计说明。算子的输入、输出及压缩公式见 [Compressor 算子说明](../README.md)。

## 为什么批次大小会影响同一个输出通道

Compressor 对隐藏状态做 KV 和 Gate 投影。矩阵乘法沿 K 维分块累加，沿 D 维把输出通道分配给不同的 Cube 核。为了让不同核错开读取输入，原实现会根据核在组内的编号选择 K 维起点，读到末尾后再从头继续。

批次变大时，设备侧的 `SetBaseSize()` 可能调整每个核负责的输出通道数 `dBaseSize`。同一输出通道随之分配到另一个组内核，K 维累加的先后顺序也会改变。浮点加法存在舍入误差，计算顺序不同可能产生不同的低位结果。

以隐藏维度 4096、输出维度 128 为例。每个 K 块包含 256 个元素，下面跟踪从 0 开始编号的输出通道 64。两种分块都可能出现在 A3 的性能模板中，实际选择还取决于序列长度和可用核数。

| 每核输出通道数 | 通道 64 所在的组内核编号 | 原 K 起点 | 原累加顺序 | Level 3 累加顺序 |
| --- | --- | --- | --- | --- |
| 16 | 4 | 1024 | K4 → … → K15 → K0 → … → K3 | K0 → … → K15 |
| 64 | 1 | 256 | K1 → … → K15 → K0 | K0 → … → K15 |

即使当步的 BF16 压缩结果相同，FP32 状态仍可能不同。后续 decode 会继续读取这些状态，因此回归测试需要同时检查两者。

## 如何固定 K 维起点

1. vLLM Ascend 在 `VLLM_BATCH_INVARIANT=1` 且批次一致性初始化成功时，将 NPU 确定性等级设为 3。
2. Host Tiling 读取 `context->GetDeterministicLevel()`，把是否等于 3 写入 `batchInvariant`。
3. Device 从 TilingData 取出标志，在进入投影循环前选择 K 维起点。Level 3 下所有核从 0 开始，其他等级沿用按核错峰的起点。

```cpp
const uint32_t hIdxStart = constInfo_.batchInvariant
    ? 0
    : (constInfo_.aiCoreIdx % constInfo_.dBasicBlockNum) * K_L1_BASE;
```

循环内部仍用 `(h + k + hIdxStart) % hSize` 计算偏移。Host 要求隐藏维度按 512 对齐，外层每次推进 512，内层依次取 0 和 256。起点为 0 时，每轮访问的偏移依次为 0、256、512、768，直到最后一个 K 块。分核仍可随批次变化。

**实际生效条件是算子执行时的确定性等级。** 其他调用方直接设置 Level 3 也会启用固定顺序。若只设置环境变量但等级没有变成 3，算子仍使用错峰路径。无需新增 Python 参数、Torch Schema、ACLNN 接口或构建脚本。

### 五处实现改动

以下链接固定到实现提交，便于逐项评审。

| 文件 | 作用 |
| --- | --- |
| [compressor_tiling.cpp](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_host/arch32/compressor_tiling.cpp#L1019) | 读取确定性等级 |
| [compressor_tiling_data.h](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_tiling_data.h#L49) | 通过 TilingData 传递标志 |
| [compressor_comm.h](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_comm.h#L216) | 在核内常量结构中保存标志 |
| [compressor_kernel_perf.h](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_kernel_perf.h#L245) | 初始化性能模板使用的标志 |
| [compressor_block_cube_perf.h](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/csrc/attention/compressor/op_kernel/arch32/compressor_block_cube_perf.h#L343) | 在循环外选择 K 起点 |

## 如何验收

在 Ascend A3 上使用已编译并安装对应自定义算子包和 Torch 扩展的实现版本，从仓库根目录运行[回归测试](https://github.com/wslong36/vllm-ascend/blob/629a4699f6ba0093ef57673ddd9d2064e5380c25/tests/e2e/pull_request/two_card/ops/test_compressor_batch_invariance.py)。

```bash
pytest -q tests/e2e/pull_request/two_card/ops/test_compressor_batch_invariance.py
```

测试直接将确定性等级设为 3，结束后恢复原等级。每条请求从位置 224 开始处理 32 个 token，隐藏维度为 4096。对同一目标请求复用输入、权重和初始状态，分别以 BS=1 和 BS=64 执行。

| 压缩比 | 输出维度 | 每条请求的有效压缩行数 |
| --- | --- | --- |
| 4 | 128 | 8 |
| 4 | 512 | 8 |
| 128 | 512 | 1 |

通过条件是第一个请求的全部有效压缩行和完整 FP32 状态缓存逐字节相等。忽略预留的无效输出行。另需在非 Level 3 下与修改前版本对照，检查默认行为，并分别测量 prefill 和 decode 耗时。

## 结论边界

- **已完成的本地检查**覆盖 19 个按 512 对齐的隐藏维度，共 481,536 次 K 索引对照。该检查验证访问顺序，无法证明 NPU 浮点输出或吞吐。
- **性能取舍**在于 Level 3 下多个核可能同时读取相同的 K 块。需在同一设备、相同形状上实测，不能从索引检查推断性能。
- **适用范围**为 DeepSeek V4 在 A3 上使用的原生 TND 性能路径。小形状 BSH 的 FULL_LOAD 模板、arch35 和独立的 LoRA 投影路径未纳入本次验证。
- **整网验收**还需覆盖 HC Pre、Sparse Attention 等环节，并对照不同批次下生成的 token ID 和对应的 FP32 logprob。单算子通过只能说明此处的输出与状态满足测试要求。
