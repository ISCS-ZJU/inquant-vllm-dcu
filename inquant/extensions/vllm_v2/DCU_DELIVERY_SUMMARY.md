# 海光 DCU 实验设置与指标

[六款模型结果总表](../../../README.md#实验结果) · [各方法的精度、KV 占用与端到端耗时](turboquant/evidence/README.md) · [BF16 配对数据与 LongBench](evidence/EVIDENCE.md)

六款模型均在海光 BW gfx936 上测试。Qwen2.5 系列使用 Instruct 模型。所有模型的权重均为 BF16，注意力头维度为 128。InQuant_DCU 使用 K4/V2 自适应借槽，Qwen3-14B 的 V 量化组宽为 32 个通道，其余模型为 64 个通道。[运行环境](runtime-lock.json)

## 精度评测

GSM8K 共 1,319 题，MATH-500 共 500 题，正确率为答对题数除以总题数。MATH-500 使用 `math-verify==0.8.0` 判分。

32K RULER 使用随机种子 743 生成多键检索（NIAH，`niah_multikey_1`）和变量追踪（VT，`vt`）两项任务，每项 500 题。先计算每题命中参考答案的比例，再对每项任务取平均。表中 32K RULER 得分为两项任务的等权平均。各方法的分项成绩见[精度明细](turboquant/evidence/README.md#六款模型精度对比)。

## BF16 与 InQuant_DCU 配对结果

下表每格均按 **BF16 / InQuant_DCU** 排列。最后一列统计 32K 合成口令检索的命中次数。每种方法计时两轮，每轮 5 次。每次读入 32,640 个 token，生成 128 个 token，检查输出是否包含目标口令。该列不参与 RULER 计分。

| 模型 | GSM8K 答对题数 | MATH-500 答对题数 | 32K RULER | 32K 口令命中次数（各 10 次） |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 1,212 / 1,205 | 383 / 384 | 96.60% / 94.92% | 10 / 10 |
| Qwen2.5-32B | 1,264 / 1,254 | 409 / 406 | 99.58% / 99.56% | 10 / 10 |
| Qwen2.5-72B | 1,258 / 1,254 | 423 / 419 | 100.00% / 100.00% | 10 / 10 |
| Qwen3-8B | 1,213 / 1,190 | 406 / 404 | 99.58% / 99.34% | 10 / 10 |
| Qwen3-14B | 1,237 / 1,232 | 423 / 414 | 100.00% / 100.00% | 10 / 10 |
| Qwen3-32B | 1,232 / 1,238 | 426 / 424 | 99.96% / 99.96% | 10 / 10 |

## 32K 有效 KV 占用

对同一模型，在请求结束时汇总各卡有效 KV 字节数。InQuant_DCU 统计压缩 K/V、页元数据和保留的 BF16 K/V。这里仅统计请求实际使用的缓存，不包含空闲缓存池、模型权重或临时工作区。

- **BF16 与 TurboQuant** 使用与 InQuant_DCU 相同的 vLLM 推理环境。每种方法的有效 KV 占用按每卡字节数乘以张量并行度计算。
- **[SnapKV](https://arxiv.org/abs/2404.14469)** 在 Transformers 4.53.3 上使用 KVPress 0.2.0 的 `SnapKVPress`。每款模型分别用 SnapKV 和 InQuant_DCU 处理同一组两条请求，输出长度固定为 128 个 token。SnapKV 根据末尾观察窗口的注意力分数保留 50% 的预填充 token，解码时追加缓存，按最终 K/V 张量的实际字节数统计。[SnapKV 测试脚本](../../scripts/run_eval.py)

节省比例为 `(1 − InQuant_DCU 有效 KV 字节数 / 对照方法有效 KV 字节数) × 100%`。正值越大，节省的空间越多。[各方法的 KV 占用与计算示例](turboquant/evidence/README.md#32k-kv-占用)

## 32K 端到端耗时

计时从向 vLLM 提交已分词的输入开始，到收到最后一个生成 token 结束。各方法使用 vLLM Model Runner V2、eager 模式和每页 64 个 token 的 KV 缓存，每次只处理一个请求。对同一模型，固定权重、卡组、输入、输出长度和每卡 KV 池预算。SnapKV 使用不同的推理框架，仅参与 KV 占用比较。

下列测试分别计算同一轮或同一批次内的耗时变化。负值表示 InQuant_DCU 更快。

| 测试 | 比较方法 | 数据与用途 |
| --- | --- | --- |
| [TurboQuant 四轮对照](turboquant/evidence/README.md#端到端耗时变化) | 各方法独立选参，两组输入各按正序和逆序运行 | 首页耗时列采用四轮相对 TurboQuant 4-bit NC 的平均变化，明细同时列出 3-bit NC 结果 |
| [BF16 两轮对照](evidence/EVIDENCE.md#与-bf16-的两轮计时) | 固定 InQuant_DCU 参数，第二轮交换运行顺序 | 逐轮比较 InQuant_DCU 和 BF16 的耗时中位数 |
| [参数对照](evidence/EVIDENCE.md#参数对照) | 每个候选参数组合与同批 BF16 比较 | 检查参数对耗时的影响，包括三款模型每批封存 128 页和 512 页的对照 |
