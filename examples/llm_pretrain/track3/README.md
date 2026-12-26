# Track 3 Optimizer Benchmark

These NeMo AutoModel recipes reproduce the experimental setup of [Hyperball, Figure 4](https://arxiv.org/abs/2606.16899v2) using a dense GPT trained from scratch. They use the native AutoModel DDP training and evaluation loops. The reference is the [Track 3 table and embedded training scripts](https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb/records/track_3_optimization) at commit `5b957bb4bc594be249c50a70e350e659b32075fb`.

| Recipe | Reference | Updates | Matrix LR | Weight Decay | Training Shards |
|---|---|---:|---:|---:|---:|
| [`adamw.yaml`](adamw.yaml) | #2 AdamW | 5,625 | 0.0015 | 0.10 | 30 |
| [`adamh.yaml`](adamh.yaml) | #4 AdamH | 4,875 | 0.018 | 0 | 26 |
| [`muonh.yaml`](muonh.yaml) | #5 MuonH | 3,325 | 0.018 | 0 | 18 |
| [`muonw.yaml`](muonw.yaml) | #12 tuned Muon with decay | 3,350 | 0.035 | 0.025 | 18 |
| [`adam.yaml`](adam.yaml) | Supplemental Adam control | 5,625 | 0.0015 | 0 | 30 |

The authors report #12 at **3,325**, 25 updates before its schedule ends. Retain both measurements. The supplemental control uses Adam for the hidden matrices with the #2 schedule and initialization. Only #2, #4, #5, and #12 have published reference curves. These runs compare whole recipes. Initialization, RMSNorm precision, learning rates, optimizer settings, and schedules can all differ.

## Run on 8 GPUs

Use an AutoModel environment with [Dion](https://github.com/microsoft/dion/tree/7452a5823cf9655b93c3f1d8020b4ebb2535239b) and BF16-capable GPUs. From the checkout root, stage the numbered GPT-2 token shards of [FineWeb10B](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c) and run the recipes. The full set of shards requires about 6.2 GB.

```bash
hf download kjj0/fineweb10B-gpt2 --repo-type dataset \
  --revision 889765ea1f903759787add96995d81171b632d0c \
  --local-dir data/fineweb10B fineweb_val_000000.bin fineweb_train_{000001..000030}.bin

automodel examples/llm_pretrain/track3/adamw.yaml --nproc-per-node 8
automodel examples/llm_pretrain/track3/adamh.yaml --nproc-per-node 8
automodel examples/llm_pretrain/track3/muonw.yaml --nproc-per-node 8
automodel examples/llm_pretrain/track3/muonh.yaml --nproc-per-node 8
```

To use a different dataset directory, set both `dataset.data_dir` and `validation_dataset.data_dir` to the same path. The native trainer reports zero for `grad_norm` when clipping is disabled and no norm is measured. Each run writes metrics beneath its configured `checkpoint.checkpoint_dir`. The examples disable checkpoint saves. Choose a fresh output directory when repeating a run. Reducing `step_scheduler.max_steps` stops early while preserving the original schedule horizon.

## What to Compare

When comparing runs, account for these settings and implementation differences:

- The model has 12 blocks, width 768, 6 heads of 128 dimensions each, a padded vocabulary of 50,304, half-truncated RoPE, and an untied, zero-initialized head. The embedding is BF16. The other parameters and rotary frequencies are FP32. Submission #12 applies the residual RMSNorm gains in the activation dtype. The other three use FP32.
- Each update uses 512 sequences of length 1,024. Read contiguous training windows in filename order, shift labels by one token, and discard each shard's unused suffix. Validation partitions a single fixed 10,485,760-token window across ranks before microbatching. Compare global mean validation cross-entropy at the same update count.
- The recipe sums token losses and sums DDP gradients without clipping. It divides detached losses by the token count for reporting. All runs use three auxiliary AdamW groups with zero decay for embeddings, head weight, and vectors. Hyperball constrains each of the 72 hidden matrices independently.
- The two Muon recipes set `optimizer.ns_variant: hyperball_12`. This selects the published BF16 polynomial with coefficients `(2, -1.5, 0.5)`, 12 iterations, and a normalization stabilizer of `1e-7`. Ordinary AutoModel `MuonConfig` and `MuonHConfig` retain the default `ns_variant: dion` with Dion's five coefficient triples. Muown's integer `ns_steps` controls its own iteration.
- The examples fix the seed to `20261207` for auditability. The published scripts did not pin a seed. Matching an isolated Newton–Schulz operator does not establish identical training trajectories. Dion accumulates an unnormalized momentum sum and hands its callback a BF16 tensor. The submission compiles an EMA with the orthogonalization. Their arithmetic is proportional before rounding. AutoModel MuonH measures the update norm in FP32 and uses a stored initial radius, while the submission uses the BF16 direction norm and recomputes the weight norm at each step. DDP can also reduce gradients in a different order. Report the full validation curve, endpoint, seed, and uncertainty across repeated runs.

## Reference Scripts

The [original records](https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb/records/track_3_optimization/results) contain the training source followed by the log. Refer to the [MIT notice](LICENSE.modded-nanogpt).

| Submission | File Under `records/track_3_optimization/results/` |
|---|---|
| #2 | `a63a68d1-24aa-4a22-af9a-224e43209ea4.txt` |
| #4 | `20260430_adamh/7533dd87-107f-4a4f-8229-acbec0fb00ac.txt` |
| #5 | `20260430_muonh/9319c798-6643-464a-b407-b05468e468f5.txt` |
| #12 | `1bd8db7a-f3a3-4195-856d-cab7e0816443.txt` |
