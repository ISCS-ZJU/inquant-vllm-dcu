# 模型下载与验证

在仓库根目录运行下列命令。下载只依赖 `huggingface-hub` 和 `requests`，可在独立的 Python 环境中完成。示例下载 Qwen3-8B。

```bash
python -m venv .venv-download
.venv-download/bin/python -m pip install huggingface-hub requests
.venv-download/bin/python inquant/scripts/download_model.py \
  --repo Qwen/Qwen3-8B \
  --destination models/Qwen3-8B \
  --manifest results/Qwen3-8B.json
```

## 固定提交

[下载脚本](scripts/download_model.py)按仓库名选用下表中的 Hugging Face 提交，并逐项核对[模型文件清单](extensions/vllm_v2/turboquant/checksums)。表中提供的是满足清单的复现来源。省略 `--repo` 时下载 Qwen2.5-7B-Instruct。下载其他模型时请同时更换仓库名、目标目录和报告路径。每个模型使用单独的空目录，续传时沿用原目录。

| 仓库 | 固定提交 | 必需文件数 |
| --- | --- | ---: |
| `Qwen/Qwen2.5-7B-Instruct` | [`a09a35458c702b33eeacc393d103063234e8bc28`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) | 8 |
| `Qwen/Qwen2.5-32B-Instruct` | [`5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/tree/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd) | 25 |
| `Qwen/Qwen2.5-72B-Instruct` | [`495f39366efef23836d0cfae4fbe635880d2be31`](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/tree/495f39366efef23836d0cfae4fbe635880d2be31) | 45 |
| `Qwen/Qwen3-8B` | [`b968826d9c46dd6066d109eabc6255188de91218`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | 13 |
| `Qwen/Qwen3-14B` | [`40c069824f4251a91eefaf281ebe4c544efd3e18`](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) | 16 |
| `Qwen/Qwen3-32B` | [`9216db5781bf21249d130ec9da846c4624c16137`](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | 25 |

这六个仓库可省略 `--revision`。显式指定时请使用表中的完整提交号。其他仓库保留通用下载方式，`--revision` 默认为 `main`，脚本按文件后缀选择模型文件并校验上游内容标识。

## 校验结果

脚本先按 [runtime.json](extensions/vllm_v2/turboquant/runtime.json) 确认清单本身的 SHA-256，再比对每个必需文件的上游标识和清单中的 SHA-256。已下载的文件也会重新校验。除 Qwen2.5-7B-Instruct 外，另五份清单均要求原仓库的 `LICENSE`，其中 Qwen2.5-72B-Instruct 的内容与其他四款不同。若已有目录缺少文件，重新执行同一条下载命令即可补齐。

命令成功退出并输出 `DOWNLOAD_COMPLETE` 后，可在 `--manifest` 指定的报告和模型目录中的 `inquant_download_manifest.json` 查看仓库、提交号、文件名、字节数和 SHA-256。

运行 32K 对比前，在[已配置的推理环境](../README.md)中再核对源码、权重、分词器和提示。下列命令无需启动推理引擎。校验通过时会输出 `Matched 13 checkpoint files for Qwen3-8B`。

```bash
python inquant/extensions/vllm_v2/turboquant/verify_runtime.py \
  --model Qwen3-8B --weights models/Qwen3-8B
```
