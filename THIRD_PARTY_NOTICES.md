# Third-party notices

The [MIT license](LICENSE) covers this project's implementation, documentation and experimental results. The [runtime lock](inquant/extensions/vllm_v2/runtime-lock.json) identifies the upstream InQuant revision. Reused source files retain their applicable notices.

## Runtime dependencies and models

PyTorch, Triton, Transformers, vLLM, OpenDAS, the Hygon plugins and math-verify are installed separately under their respective licenses. See the [DCU runtime lock](inquant/extensions/vllm_v2/runtime-lock.json) for the tested environment. Model checkpoints are downloaded separately under the terms of their respective Hugging Face repositories.

The KV cache comparison uses the [SnapKV](https://arxiv.org/abs/2404.14469) implementation in [NVIDIA KVPress](https://github.com/NVIDIA/kvpress) 0.2.0 under [Apache-2.0](inquant/third_party/licenses/Apache-2.0.txt). The implementation carries the NVIDIA copyright notice. The [TurboQuant](https://arxiv.org/abs/2504.19874) comparison uses the TurboQuant backend in vLLM. See the [DCU benchmark notes](inquant/extensions/vllm_v2/turboquant/README.md) for the backend selection and runtime checks.

Hugging Face material retains the notice included with the original upstream license copy. Copyright 2018- The Hugging Face team. All rights reserved.

## Evaluation data

The DCU accuracy runs use the [GSM8K test split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/2343f79f3640c0f795bbf4e3234396cfe9266d0f). See the [source URLs and checksums](inquant/extensions/vllm_v2/QUALITY.md). The general Hugging Face exporter also supports `openai/gsm8k`. RULER v1 workloads are generated using [NVIDIA/RULER](https://github.com/NVIDIA/RULER) at commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a` under Apache-2.0. Paul Graham essays, SQuAD, HotpotQA and NLTK resources retain their respective terms.

The [LongBench results](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench) cover the Qasper and MuSiQue subsets of `zai-org/LongBench`.

The [paired measurements](inquant/extensions/vllm_v2/evidence/EVIDENCE.md) and [TurboQuant comparisons](inquant/extensions/vllm_v2/turboquant/evidence/README.md) report results produced by this project. Source datasets and model checkpoints retain their upstream terms.
