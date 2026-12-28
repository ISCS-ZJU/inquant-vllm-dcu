# DCU 实验数据与复算

[实验设置与指标](../DCU_DELIVERY_SUMMARY.md) · [TurboQuant 实验明细](../turboquant/evidence/README.md) · [六款模型结果总表](../../../../README.md#实验结果)

## 复算配对结果

在仓库根目录运行以下命令。复算使用 Python 3.10 或更高版本的标准库，无需 DCU 和模型权重。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py --check
```

加上 `--check` 时，若配对检查未达标或 32K 计时请求无效，脚本会返回非零退出码。该检查不对耗时降幅设定阈值。

[measurements.json](measurements.json) 中的 `models` 按模型名称组织。数据中的 `fused` 表示 InQuant_DCU。各项 `passed` 的阈值和汇总条件见[配对检查的判定规则](../DCU_DELIVERY_SUMMARY.md#配对检查的判定规则)。

| 字段 | 记录内容与算法 |
| --- | --- |
| `math` | `bf16` 和 `fused` 按相同题序记录 0 或 1。正确率为 1 的个数除以题数。详见 [GSM8K 与 MATH-500 判分规则](../DCU_DELIVERY_SUMMARY.md#精度评测) |
| `ruler` | 每行按 BF16 / InQuant_DCU 排列。分别计算 `niah_multikey_1` 和 `vt` 的逐题平均分，再对两项等权平均 |
| `e2e.arms` | 每条计时记录依次为输入 token 数、输出 token 数、口令是否命中和端到端耗时（秒）。`warmups` 单独记录预热次数 |
| `snapkv.requests` | 每行依次为输入 token 数、输出 token 数、SnapKV 有效 KV 字节数和 InQuant_DCU 有效 KV 字节数。每款模型两次配对的字节数一致 |
| `capacity`、`short_recheck` | Qwen2.5-72B 的缓存容量和短请求检查结果 |

文件顶层的 `parity_diagnostics` 记录参数对照结果。[LongBench 逐题得分](longbench.json)与 [TurboQuant 四轮对照数据](../turboquant/evidence/measurements.csv)分别存放在独立文件中。

## 与 BF16 的两轮计时

每次请求输入 32,640 个 token，生成 128 个 token。每轮每种方法预热 2 次、计时 5 次，第二轮交换运行顺序。按 `(InQuant_DCU 中位耗时 / 同轮 BF16 中位耗时 − 1) × 100%` 计算，正值表示 InQuant_DCU 用时更长，负值表示更快。下表使用 `e2e.arms` 中的两轮记录，与首页的 [TurboQuant 四轮对照](../turboquant/evidence/README.md#端到端耗时变化)分别统计。

| 模型 | 第一轮耗时变化 | 第二轮耗时变化 |
| --- | ---: | ---: |
| Qwen2.5-7B | +8.31% | +8.38% |
| Qwen2.5-32B | +9.12% | +7.73% |
| Qwen2.5-72B | +8.95% | +6.63% |
| Qwen3-8B | +8.72% | +7.23% |
| Qwen3-14B | +8.09% | +8.76% |
| Qwen3-32B | +8.05% | +3.60% |

## 参数对照

每款模型的 `parity_diagnostics` 条目用 `trial` 标识参数组合，`median_seconds` 给出同一批次内 BF16 和 InQuant_DCU 的耗时中位数。表中耗时单位为秒。相对变化由未舍入的中位数计算，基准为该行的 BF16。

| 模型 | 参数标识 | BF16 | InQuant_DCU | 相对 BF16 的耗时变化 |
| --- | --- | ---: | ---: | ---: |
| Qwen2.5-7B | `tailk512` | 5.997 | 5.956 | −0.68% |
| Qwen2.5-32B | `fusedk512` | 14.516 | 14.708 | +1.33% |
| Qwen2.5-72B | `fused512` | 19.085 | 19.060 | −0.13% |
| Qwen3-8B | `fused512` | 7.741 | 8.242 | +6.48% |
| Qwen3-14B | `fused512` | 8.670 | 8.772 | +1.18% |
| Qwen3-32B | `fusedk512` | 15.331 | 15.225 | −0.69% |

### 每批封存页数对耗时的影响

以下三款模型还提供 `followup` 逐请求记录。每款模型依次运行 BF16、每批封存 128 页的 InQuant_DCU（`fused128`）和每批封存 512 页的 InQuant_DCU（`fused512`）。三组使用相同的 32K 请求和每卡 KV 池预算，各预热 2 次、计时 5 次。TP 为张量并行度，耗时为 5 次计时的中位数，单位为秒。

| 模型 | TP | BF16 | 128 页 | 512 页 | 512 页相对 BF16 | 512 页相对 128 页 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-72B | 4 | 19.085 | 20.505 | 19.060 | −0.13% | −7.05% |
| Qwen3-8B | 1 | 7.741 | 8.593 | 8.242 | +6.48% | −4.08% |
| Qwen3-14B | 2 | 8.670 | 9.401 | 8.772 | +1.18% | −6.69% |

三款模型的每种方法都在 5 次计时请求中命中了目标口令。命中口令只要求输出包含正确答案。`output_matches` 另行比较完整的 token 序列。两种封页设置在全部 15 对请求上的输出逐 token 一致。与 BF16 比较时，两种设置在 Qwen3-8B 和 Qwen3-14B 上均为 5 次全部一致，在 Qwen2.5-72B 上均为 5 次全部不同。

## LongBench

以下结果按 [longbench.json](longbench.json) 中的 `qasper` 和 `musique` 记录汇总。[run_longqa.py](../scripts/run_longqa.py) 的 `prepare` 和 `summary` 使用 NarrativeQA 与 Qasper，不能直接生成下表。

三个模型均使用两张海光 DCU（TP = 2）。每款模型测试 16 道 Qasper 和 16 道 MuSiQue 题目。每格依次列出 **BF16 / InQuant_DCU** 的结果。

| 模型 | 平均 F1（× 100） | 命中全部事实要点的题数（共 32 题） |
| --- | ---: | ---: |
| Qwen3-8B | 30.60 / 33.91 | 21 / 20 |
| Qwen3-14B | 30.72 / 30.61 | 23 / 22 |
| Qwen3-32B | 33.73 / 36.14 | 23 / 23 |

`requests` 按题目顺序记录数据集名、F1 和是否命中全部事实要点。对照组使用 `bf16`。InQuant_DCU 在 Qwen3-8B 和 Qwen3-32B 上使用 `fused`，在 Qwen3-14B 上使用 `g32_fused`（V 组宽为 32）。将 32 道题的 F1 均值乘以 100 得到第二列，统计 `all_facts_matched` 为真的题数得到第三列。

项目生成的数值与复算代码采用 [MIT 许可证](../../../../LICENSE)。上游数据、模型和外部实现见[第三方声明](../../../../THIRD_PARTY_NOTICES.md)。
