# Third-party notices

The [MIT license](LICENSE) applies to the repository's implementation and documentation. The upstream InQuant source revision is listed in the [runtime lock](inquant/extensions/vllm_v2/runtime-lock.json). Applicable notices in reused source files are retained.

## Runtime dependencies and models

PyTorch, Triton, Transformers, vLLM, OpenDAS, the Hygon plugins and math-verify are installed separately under their respective licenses. Fixed runtime revisions are documented in the [DCU runtime lock](inquant/extensions/vllm_v2/runtime-lock.json). Model checkpoints are downloaded separately under their respective Hugging Face repository terms.

The space baseline uses the SnapKV implementation shipped in [NVIDIA KVPress](https://github.com/NVIDIA/kvpress) 0.2.0 under [Apache-2.0](inquant/third_party/licenses/Apache-2.0.txt). The implementation in that wheel carries the NVIDIA copyright notice.

Hugging Face material retains the notice included with the original upstream license copy. Copyright 2018- The Hugging Face team. All rights reserved.

## Evaluation data

GSM8K and MATH-500 are obtained from `openai/gsm8k` and `HuggingFaceH4/MATH-500`. RULER v1 workloads are generated using [NVIDIA/RULER](https://github.com/NVIDIA/RULER) at commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a` under Apache-2.0. Paul Graham essays, SQuAD, HotpotQA and NLTK resources retain their respective terms. Preparation manifests record source URLs and hashes.

LongBench workloads use the Qasper and MuSiQue subsets of `zai-org/LongBench`, with its source revision pinned in [the runner](inquant/extensions/vllm_v2/scripts/run_longqa.py).

The [project MIT license](LICENSE) covers the [numeric evidence](inquant/extensions/vllm_v2/evidence/EVIDENCE.md) produced by this project, the verification code and accompanying documentation. Source datasets and model checkpoints retain their upstream terms.
