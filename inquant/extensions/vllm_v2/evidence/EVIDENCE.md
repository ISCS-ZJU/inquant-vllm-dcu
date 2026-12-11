# DCU 实验数据与复算

| 文件 | 内容 |
| --- | --- |
| [measurements.json](measurements.json) | 六款模型在 GSM8K、MATH-500 和 RULER 上的逐题得分、逐请求端到端耗时与长度、SnapKV 与 InQuant_DCU 的活动 KV 字节，以及容量和候选诊断记录 |
| [release.json](release.json) | 原始实验包、冻结源码、运行环境和评测 wheel 的 SHA-256 |
| [运行环境锁](../runtime-lock.json) | 实测海光环境及插件提交 |

在仓库根目录用 Python 3.10 或更高版本复算，脚本只使用标准库。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py
```

`math` 中的 0/1 字符串按冻结题序配对。`ruler` 每行先 BF16、后 InQuant_DCU，两个任务等权。`e2e` 的正式请求依次记录输入长度、输出长度、命中和端到端秒数，预热记录数量。`snapkv` 每行是输入长度、输出长度、SnapKV 活动 KV 字节和 InQuant_DCU 活动 KV 字节。`parity_diagnostics` 记录候选与同批 BF16 的中位耗时和归档指纹。补测记录还附有 `followup`，包含三路按相同题序配对的计时（字段顺序同 `e2e`）、逐题输出是否一致、设备配置及输入包指纹。

归档的 `fused` 模式和 `fused128`、`fused512` 两种封页批次均对应 InQuant_DCU，这些字段名用于重放已发布的记录。

[六款模型实验结果](../DCU_DELIVERY_SUMMARY.md)可直接从上述数值复算。完整日志、冻结源码包、原始实验包和模型权重由原实验环境归档。已取得原始归档时，可通过以下命令核对源码、wheel、逐项结果和原件指纹。

```bash
python -B inquant/extensions/vllm_v2/scripts/verify_dcu_evidence.py --root /path/to/dcu-discovery
```

归档的 `source.zip`、运行环境文件和两个 wheel 使用 [release.json](release.json) 中的历史指纹。用 Python 3.12.14、setuptools 78.1.0 和 `SOURCE_DATE_EPOCH=1796256000` 从归档源码重建，可核对两个 wheel 的 SHA-256。当前源码以本仓库版本为准。

本项目生成的实验数值和复算代码适用[项目 MIT 许可证](../../../../LICENSE)。上游数据、模型和外部实现见[第三方声明](../../../../THIRD_PARTY_NOTICES.md)。

## 交付配置的端到端计时

每条请求使用 32,640 个输入 token 和 128 个输出 token。每轮的 BF16 和 InQuant_DCU 各预热两条请求，再计时五条，第二轮交换两路运行顺序。每列以当轮 BF16 的中位耗时为基线，正值表示 InQuant_DCU 的交付配置用时更长。

| 模型 | 第一轮耗时变化 | 第二轮耗时变化 |
| --- | ---: | ---: |
| Qwen2.5-7B | +8.31% | +8.38% |
| Qwen2.5-32B | +9.12% | +7.73% |
| Qwen2.5-72B | +8.95% | +6.63% |
| Qwen3-8B | +8.72% | +7.23% |
| Qwen3-14B | +8.09% | +8.76% |
| Qwen3-32B | +8.05% | +3.60% |

## 同批 BF16 候选补测

2026-12-09 在同一海光节点的独立卡组补测三款模型。每款依次跑 BF16、128 页封页批次的 InQuant_DCU 交付配置、512 页封页批次的 InQuant_DCU 候选。三路固定 32,640 个输入 token、128 个输出 token 和同一 KV 池预算，各预热 2 条，再计时 5 条。8B 与 14B 的计时部分重叠，72B 在两款模型完成后进入 BF16 计时阶段。

| 模型 | 卡位与并行度 | BF16 中位耗时 | 128 页中位耗时 | 512 页中位耗时 | 512 页相对 BF16 | 512 页相对 128 页 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-72B | 1、2、5、6（TP4） | 19.085 秒 | 20.505 秒 | 19.060 秒 | −0.13% | −7.05% |
| Qwen3-8B | 3（TP1） | 7.741 秒 | 8.593 秒 | 8.242 秒 | +6.48% | −4.08% |
| Qwen3-14B | 7、8（TP2） | 8.670 秒 | 9.401 秒 | 8.772 秒 | +1.18% | −6.69% |

三款模型的各路都命中 5/5 道检索题，128 页和 512 页两路的输出逐 token 一致均为 5/5。InQuant_DCU 的两种配置各自与 BF16 比较时，8B 和 14B 均为 5/5，72B 均为 0/5。72B 的 512 页配置与同批 BF16 的中位耗时相差约 24 毫秒。

三份归档的退出码均为 0。日志中的 `TypeError` 出现在 vLLM 清理完成后的 `AsyncLLM.__del__`，已核对各路逐请求记录齐全。

## LongBench

以下为海光 TP2 的实测配对。每种路径都测试 16 道 Qasper 和 16 道 MuSiQue。F1 为 32 道题的均值，事实全中是满足全部人工判定要点的题数。

| 模型 | F1（BF16／InQuant_DCU） | 事实全中（BF16／InQuant_DCU） |
| --- | ---: | ---: |
| Qwen3-8B | 30.60／33.91 | 21／20 |
| Qwen3-14B | 30.72／30.61 | 23／22 |
| Qwen3-32B | 33.73／36.14 | 23／23 |

Qwen3-14B 的 InQuant_DCU 使用 32 通道 V 组宽。数值记录保留各路径按题对齐的 F1 和事实命中、原始评分文件路径与 SHA-256。重放这些样本时，用原实验冻结的输入调用 `run`。[LongBench 数值记录](longbench.json) · [复跑脚本](../scripts/run_longqa.py)
