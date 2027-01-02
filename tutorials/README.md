# NeMo AutoModel Tutorials

End-to-end tutorials covering the LLM customization lifecycle using [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel).

| Tutorial | Dataset | Description | Instance Type | Launch on Brev |
| --- | --- | --- | --- | --- |
| Domain Adaptive Pre-Training (DAPT) | Domain-specific text corpus | Continued pre-training of a foundation model on domain data to improve in-domain performance. | Coming soon | Coming soon |
| Supervised Fine-Tuning (SFT) | Instruction tuning data | Full-parameter fine-tuning to adapt a pre-trained model to follow instructions. | Coming soon | Coming soon |
| [**Fine-Tune Dory 2.0 on Riemann-8K**](../docs/guides/llm/dory2-riemann.mdx) | [Riemann-8K-SFT](https://huggingface.co/datasets/WaltonFuture/Riemann-8K-SFT) | Compare Lean proof success before and after one epoch of full-parameter SFT. | 4 × GB200 | — |
| [**Parameter-Efficient Fine-Tuning (PEFT)**](./llama-peft/finetune.ipynb) | [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | Memory-efficient LoRA fine-tuning for task adaptation. | L40S | [![Launch on Brev](https://brev-assets.s3.us-west-1.amazonaws.com/nv-lb-dark.svg)](https://brev.nvidia.com/launchable/deploy/now?launchableID=env-3DzJSOSWZJuHOqMbZ43Z0knmToC) |
| [**Nemotron 4 Lightning and Super for text-to-SQL**](../docs/guides/llm/nemotron-4-spider.mdx) | [Spider 1.0](https://huggingface.co/datasets/xlangai/spider) | Compare full SFT and LoRA with vLLM and test generated SQL on unseen databases. | 4–32 × GB300 | --- |
| Evaluation | Standard benchmarks | Evaluate AutoModel checkpoints with lm-evaluation-harness. | Coming soon | Coming soon |
| Reasoning SFT | Reasoning instruction data | Fine-tune a model to selectively enable chain-of-thought reasoning via system prompt control. | Coming soon | Coming soon |
| [**Nemotron Parse Fine-Tuning**](./nemotron-parse/finetune.ipynb) | [Invoices](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1) | Fine-tune Nemotron Parse v1.1 for structured document extraction. | L40S | [![Launch on Brev](https://brev-assets.s3.us-west-1.amazonaws.com/nv-lb-dark.svg)](https://brev.nvidia.com/launchable/deploy?launchableID=env-3E4KEpLPd6a7KBEDSvQfKelkgTO) |
| [**Text Embedding Model Fine-Tuning**](./embedding-biencoder/finetune.ipynb) | [embed-nemotron-dataset-v1](https://huggingface.co/datasets/nvidia/embed-nemotron-dataset-v1) | Contrastive fine-tuning of Ministral-3-3B-Instruct-2512-BF16 with in-batch and hard negatives for semantic search and dense retrieval. | L40S | --- |
| [**Fine-tune a robot policy on LIBERO (Praxis-1)**](./praxis-1-libero/README.md) | LIBERO-Spatial human demonstrations (public, CC BY 4.0) | Convert the benchmark demonstrations by re-executing them, fine-tune the 27B world-action model with all weights, and evaluate before / after with the standard LIBERO protocol (0 -> 90.2 % success over 500 paired episodes). | 8 x H100 80 GB | --- |

## Prerequisites

- [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) installed (see the AutoModel README for setup instructions).
- NVIDIA GPU(s) with sufficient memory (specific requirements noted per tutorial).
- A [Hugging Face](https://huggingface.co/) account and API token for accessing gated models such as Llama.
- Access to tutorial data from the [Hugging Face Datasets Hub](https://huggingface.co/datasets) or your own local JSONL/bin-idx datasets, depending on the tutorial.

## Pipeline Overview

These tutorials cover four stages of the LLM customization lifecycle:

```mermaid
flowchart LR
    foundation[Foundation Model] --> dapt[DAPT] --> sft[SFT / PEFT] --> eval_sft[Evaluation]
    foundation --> reasoning[Reasoning SFT] --> eval_reasoning[Evaluation]
```

- **DAPT**: Inject domain knowledge via continued pre-training.
- **SFT / PEFT**: Teach the model to follow instructions or solve specific tasks.
- **Reasoning SFT**: Teach the model chain-of-thought reasoning with on/off control.
- **Evaluation**: Measure quality on standard benchmarks after each stage.

For reinforcement learning from human feedback (RLHF / DPO / PPO), see [NeMo-RL](https://github.com/NVIDIA/NeMo-RL).
