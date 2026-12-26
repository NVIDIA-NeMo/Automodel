# CI Tests

Configuration, scripts, and utilities for AutoModel's CI recipe validation pipeline.

## Directory Structure

```
ci_tests/
  configs/{test_folder}/
    convergence_recipes.yml     # Recipes included in convergence scope (2x time)
    override_recipes.yml        # Exemptions, known issues
  scripts/
    finetune_launcher.sh        # Finetune + checkpoint robustness test runner
    vllm_launcher.sh            # vLLM deployment test runner
  golden_values/{test_folder}/
    {model}/{config}_{gpu}.jsonl  # Reference loss curves
  utils/
    generate_ci_tests.py        # Generates CI pipeline YAML from recipe configs
```

## Pipeline Generation

`generate_ci_tests.py` selects the recipes for the given scope and test folder, reads each recipe's `ci:` section from the YAML under `examples/`, and outputs a CI pipeline YAML with one job per recipe.

**Scopes:**
- **nightly** -- Recipes whose `ci.nemo_ci_schedule` is `nightly` or `nightly,release`
- **release** -- Recipes whose `ci.nemo_ci_schedule` is `release` or `nightly,release`
- **convergence** -- Recipes in `convergence_recipes.yml`, time automatically doubled
- **performance** -- Every recipe YAML under `examples/llm_benchmark/` and `examples/vlm_benchmark/`

Any other scope generates an empty pipeline. The nightly and release scopes cover these
test folders, listed in `NEMO_CI_SCHEDULE_FOLDERS`:

| Test folder | Recipes |
|-------------|---------|
| `llm_finetune` | `examples/llm_finetune/` |
| `llm_pretrain` | `examples/llm_pretrain/` |
| `vlm_finetune` | `examples/vlm_finetune/` |
| `diffusion_finetune` | `examples/diffusion/finetune/` |
| `dllm_sft` | `examples/dllm_sft/` |
| `retrieval_bi_encoder` | `examples/retrieval/bi_encoder/` |
| `retrieval_cross_encoder` | `examples/retrieval/cross_encoder/` |

**Stage assignment** is based on recipe type and configuration:

| Stage | Criteria |
|-------|----------|
| `sft` / `peft` | No `checkpoint_robustness` |
| `sft_ckpt_robustness` / `peft_ckpt_robustness` | Has `checkpoint_robustness` |
| `sft_vllm_deploy` / `peft_vllm_deploy` | Has `vllm_deploy: true` |
| `benchmark` | Filename contains `benchmark` |

SFT vs PEFT is determined by whether `peft` appears in the recipe filename.

## Recipe CI Configuration

Every recipe YAML under `examples/` must declare `ci.nemo_ci_schedule` and either a nonempty
`ci.cluster_tag` or boolean `ci.deprecated: true` (enforced by `tools/lint_example_yamls.py`).
Deprecated configurations remain available as examples, but generate no training,
checkpoint, deployment, or evaluation jobs in any CI scope. This applies even
when a recipe also sets `allow_failure`, a hardware tag, or optional variants.
An entirely excluded nonempty scope gets a lightweight completion job.
Utility configs excluded by the linter are exempt. The tag selects GPU hardware,
such as `h100`, `gb200`, or `gb10`, rather than a specific cluster.

`ci.nemo_ci_schedule` selects the NeMo-CI scopes that run the recipe. It must be exactly one of:

| Value | Runs in |
|-------|---------|
| `nightly,release` | nightly and release |
| `nightly` | nightly only |
| `release` | release only |
| `skipped` | neither |

Deprecated recipes and recipes outside these test folders must use `skipped`. To keep a recipe
out of the nightly and release runs only, set `skipped` rather than adding an `override_recipes.yml` exemption:
exemptions also apply to performance runs from `ci.perf_testing`. The `ci.nightly` and `ci.release`
mappings only override recipe settings when the recipe runs in that scope; they do not select it.
The YAML linter allows only these dotted recipe overrides in every CI scope
(`nightly`, `release`, `convergence`, `performance`, and `checkpoint_robustness`):
`step_scheduler.max_steps`, `step_scheduler.ckpt_every_steps`, `step_scheduler.val_every_steps`,
and `lr_scheduler.lr_warmup_steps`. Declare batch sizes, datasets, packing, and dataloaders
at the top level so CI runs the workload described by the recipe. Top-level `ci`
keys are restricted to scheduling, resources, and test metadata; `ci.local_batch_size`
and `ci.ep_size` are unsupported. Checkpoint harness controls listed in
`config_templates/ci_config.yaml` remain valid under `ci.checkpoint_robustness`.

Newly added recipes that CI runs (a `ci.nemo_ci_schedule` other than `skipped`, a performance benchmark, or a
convergence list entry) must also declare `recipe_owner`, `time`, and `nodes` (enforced by
`validate_new_recipe_ci.py`); pre-existing recipes are grandfathered for these three fields:

```yaml
ci:
  nemo_ci_schedule: nightly,release     # Required. nightly, release, nightly,release, or skipped
  cluster_tag: h100               # Required unless ci.deprecated is true. GPU hardware selector
  recipe_owner: username          # Required. Maintainer's handle
  time: "00:25:00"                # Required. SLURM wall time (HH:MM:SS)
  nodes: 2                        # Required for new recipes. SLURM node count (omitted -> defaults to 1)
  node_multiplier: true           # Optional. Dynamic node scaling
  max_steps: 50                   # Optional. Override max training steps for CI
  nproc_per_node: 1               # Optional. GPUs per node, overrides cluster default (CI var: CONFIG_NPROC_PER_NODE)
  env_vars:                       # Optional. Environment variables forwarded to the job
    REQUIRE_FINITE_METRICS: "true" # Fail when no step metrics are logged or loss/grad_norm is non-finite
  vllm_deploy: true               # Optional. Enable vLLM deployment test
  vllm_deploy_time: "00:30:00"    # Optional. Override the vLLM deploy SLURM wall time (defaults to 00:10:00)
  checkpoint_robustness:          # Optional. Enable robustness testing
    tokenizer_name: org/model
    parity_sequence_length: 2048  # Optional. Full-logit parity prompt length (default: 2048; 1K-4K recommended)
    # cross_framework_gate_sequence_length: 128  # Exceptional: gate Phases 0/3 on this prefix of the same forward
    # capture_router_diagnostics: true  # GLM-only Phase 0 router evidence; disabled by default
    # shape_diagnostic: {sweep_lengths: [128, 256, 512, 1024]}  # Optional informational HF calibration sweep
    parity_tolerance_profile: standard  # Optional: strict, standard (default), or relaxed
    hf_device_map_auto: true      # Optional. Use for large HF reference loads that do not fit on one GPU
    # skip_resume: true           # Exceptional: skip native-checkpoint resume (Phase 4)
    # See checkpoint robustness section for all options
  perf_testing:                   # Optional. Performance measurements run automatically from this section
                                  # Without it, none run. ci.deprecated: true also disables them.
    schedule: weekly              # Required. nightly, weekly, or disabled (keeps the settings, pauses the runs)
    time: "00:40:00"              # Optional. Wall time of the performance run (HH:MM:SS, same format as ci.time)
    warmup_steps: 10              # Optional. 0-49: leading steps of the 50 that the reported averages leave out
    fake_balanced_gate: false     # Optional boolean. Omit to use the recipe's own MoE routing setting
    fake_gate_noise: 0.0          # Optional number, 0-1. Needs fake_balanced_gate: true; > 0 unbalances routing
    benchmark_static_routing: false # Optional boolean. true needs fake_balanced_gate: true and fixed-shape batches
    dispatcher_equal_token_counts: false # Optional boolean. true needs dispatcher: hybridep and fixed-shape batches
    validation: false            # Optional boolean. Default false; true uses the recipe's validation cadence
```

Performance runs use the training recipe as their single source of truth: the same recipe class, dataset,
sequence packing, batch sizes, model/backend settings, precision, optimizer, and parallelism. Change those
settings in the recipe itself when changing the workload users should run. Generic `config_overrides` are
not supported in `ci.perf_testing`.

The optional model changes are `fake_balanced_gate`, `fake_gate_noise`, `benchmark_static_routing` and
`dispatcher_equal_token_counts`, which map to the `model.backend` fields of the same names. Omitting any of them
preserves the recipe's setting. Results with a fake gate must be identified as balanced-routing measurements, not
presented as the throughput of real routing. `fake_gate_noise` requires `fake_balanced_gate: true`: 0 routes tokens
evenly, and larger values route them unevenly to imitate a learned gate. A nonzero noise also reads one value back
to the host in every MoE layer to seed the routing. `benchmark_static_routing: true` requires
`fake_balanced_gate: true` and a noise of 0. It caches the first microbatch's routing metadata to skip
per-microbatch host syncs, so set it only on recipes whose batches all have the same shape, such as the synthetic
`llm_pretrain` counterparts of the legacy benchmarks. `dispatcher_equal_token_counts: true` tells the HybridEP
dispatcher that every expert-parallel rank dispatches the same number of tokens, so it skips the all-reduce and
host sync that size each dispatch. It requires `model.backend.dispatcher: hybridep` and, like static routing,
batches of one shape: HybridEP aborts or hangs when ranks dispatch different token counts.

`warmup_steps` does not change the run. It tells Core Models and the summary that a `--benchmark` run logs at its
end how many of the 50 steps to leave out of their averages, as `benchmark.warmup_steps` did for the legacy
benchmarking recipe. The counterparts of the legacy benchmarks in `examples/llm_benchmark/README.md` carry their
benchmark's value. A `--benchmark` run also accepts `--ci.perf_testing.json_output_path <file>`, where it writes
that summary as JSON. Example recipes must not set it.

Performance runs skip validation by default:
omitting `validation` or setting it to `false` disables both periodic and checkpoint-triggered validation.
Set `validation: true` to use the recipe's `step_scheduler.val_every_steps` and
`step_scheduler.validate_on_checkpoint` settings. This option applies only to performance CI;
ordinary training and other CI phases keep their validation behavior. The runner still disables checkpoint
saving and bounds measurement duration; these controls do not change batching or parallelism.
Synthetic `llm_benchmark` results are a separate workload and are not performance targets for real-data recipes.

## Checkpoint Robustness

When `checkpoint_robustness` is present, the robustness test runs after the finetune under the same SLURM allocation.
LLM and VLM tests run each lifecycle phase in a fresh process by default so the test models a real restart and does not
depend on Python object teardown. `process_isolation: false` retains the old single-process path as a compatibility
fallback.

The public phase model is deliberately numbered 0 through 5. The two isolated jobs that produce and consume the
source reference are implementation details of Phase 0, not separate phases.

| Phase | Default | Operation | Blocking oracle |
|-------|---------|-----------|-----------------|
| 0. Source parity | Yes | Compare the original vanilla-HF source checkpoint with a freshly constructed AutoModel before training. | Full-logit parity plus tied-input/output-embedding alias checks. |
| 1. Train, save, reference | Yes | Train for the configured short trajectory, save the checkpoint, and capture finite reference logits from the trained model. | Training and checkpoint publication complete; reference logits are finite. When Phase 4 is enabled, boundary state and continuation artifacts are also captured. |
| 2. AutoModel model reload | Yes | Reload the saved model payload through AutoModel. Dense models use the exported HF-format consolidated weights. PEFT models restore the AutoModel checkpoint payload. | Full-logit parity. PEFT additionally requires exact trainable-adapter fingerprints. |
| 3. Vanilla-HF model reload | Yes | Load the same exported dense weights with `transformers`, or the exported adapter with `peft`, and run a forward pass. | Full-logit parity. PEFT additionally requires exact saved-adapter tensor fingerprints. |
| 4. Native training resume | Yes | Restore the native distributed checkpoint at the Phase 1 boundary, including model, optimizer, scheduler, RNG, and data state, then replay identical batches. | Exact restored state and pre-update fingerprints, the first-update check, and the configured shared-trajectory loss envelope. This phase does not use KL. |
| 5. Cross-TP reload | No | Reload the exported dense weights with `cross_tp_size`. | Full-logit parity against the Phase 1 reference. |

Phases 0–4 are the core lifecycle and are enabled by default. Phase 5 is an optional topology-portability test enabled
by setting `cross_tp_size`. A phase should be skipped only for a documented incompatibility; see the skip controls below.

LLM recipes use the causal-LM harness, while `examples/vlm_finetune/` recipes use the VLM finetune recipe and
`AutoModelForImageTextToText`. VLM parity currently exercises the language path with text-only `input_ids`; real-image
multimodal parity is a separate follow-up.

The resume oracle is deliberately distinct from independent-run reproducibility. It checks scheduler position,
complete optimizer parameter-group settings, LR and weight decay, RNG state, and per-rank batch identity. On the first
shared step, after both branches have entered the same FSDP unshard/reshard lifecycle but before the optimizer update,
it requires exact rank-local model parameters and optimizer tensors. Persistent buffers at that point are recorded
diagnostically, and the gradients and post-update model/optimizer fingerprints feed the first-update check below.
Exact loss deltas and diagnostic comparisons are written for successful and failed runs.

After the native checkpoint has been restored, Phase 4 disables further checkpoint writes: the continuation is an
oracle for restored state and training trajectory, and its final checkpoint is not consumed by any later phase.

Select the Phase 4 shared scale-aware loss envelope with `resume_tolerance_profile`. Each stage allows
`atol + rtol * max(abs(uninterrupted_loss), abs(resumed_loss))`: `strict` uses `1e-6 + 0%` for both stages;
`standard` (default) uses `1e-5 + 0.2%` for the first step and `5e-3 + 0.2%` later; `relaxed` uses
`1e-4 + 0.75%` first and `1e-2 + 0.75%` later. Prefer profiles over model-specific calibration, and use `relaxed`
only for demonstrated distributed or low-precision drift after the exact state gates pass. `resume_first_loss_threshold`
and `resume_loss_threshold` remain authoritative absolute-only overrides for exceptional cases. Use
`skip_resume: true` only for an explicitly documented restore blocker.

Both runs enter the first resumed step with identical parameters, optimizer tensors, and batches, so the gradients
they produce there decide what the later-step envelope can still measure. A backward kernel that accumulates in a
run-dependent order, such as SDPA memory-efficient attention, gives the two runs gradients that differ in their last
bits. Their parameters then differ from the first update on, and later losses measure that kernel and the optimizer's
amplification of it rather than the checkpoint. The first-update check compares the gradients three ways:

- Bitwise equal: the updated parameters and optimizer tensors must be bitwise equal too, and later losses stay under
  the envelope.
- Different by at most 5% of the rank's gradient norm: the difference is attributed to kernel accumulation order, and
  later losses are reported without gating. A later loss that is not finite still fails.
- Different by more than that, or the two runs disagree on which parameters received a gradient: later losses stay
  under the envelope.

Each rank estimates the relative difference from the squared norm and eight fixed random projections of every
gradient tensor, which both processes record in float64. The `first_update` log line prints the measured value and the
outcome for every rank, on passing runs as well. Do not widen the envelope for a recipe whose gradients differ.

To hold a recipe to the first outcome, set `deterministic_algorithms: true`. Every phase then runs under strict
`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG` defaults to `:4096:8` unless the environment
already sets it, and Phase 4 fails on any gradient difference at the first resumed step. `warn_only` is not enough,
because memory-efficient attention only warns and keeps its nondeterministic backward. An op with no deterministic
CUDA implementation raises instead of drifting.

CI also reuses the normal finetune that already precedes checkpoint robustness as a separate, non-blocking training-
reproducibility metric; it does not launch another baseline. Normal finetune and checkpoint Phase 1 record per-rank
batch digests, loss, and LR. They are compared only when component fingerprints match for model initialization and
seed, dataset/dataloader ordering, batch sizes and topology, optimizer, LR scheduler, loss, and backend configuration.
Otherwise the log reports `not_comparable` and names the mismatched components. Loss differences use the separately
calibrated `training_reproducibility_loss_threshold` (default `5e-2`). Exceeding that envelope remains non-blocking but
emits a prominent `ALERT` and saves a machine-readable `report.json` in the reproducibility artifact directory. This is
an opportunistic diagnostic rather than required coverage: phase-specific overrides may make the two existing runs
incomparable, while the shared-trajectory resume check remains the blocking reproducibility oracle.

Phase 0 makes the initial HF checkpoint load part of the default contract. The raw HF reference model is loaded only
long enough to capture logits and is released before the trainer model is constructed. This catches remote-code,
force-HF, custom-model, and tied/untied `lm_head` regressions before training can obscure them.

The AutoModel side always keeps the recipe's configured attention backend. The independent vanilla-HF reference uses
that backend when the pinned Transformers model declares support for it; otherwise it uses `eager` and logs an
attention-compatibility fallback. This preserves a working HF reference instead of making a recipe backend that HF
cannot execute look like a checkpoint failure.

For large reference models, set `hf_device_map_auto: true` so HF can use `device_map="auto"` instead of placing the
whole reference load on one rank's GPU. This remains opt-in: small models keep the simpler single-device HF load,
while large models (for example 9B+ or configs that already require multi-GPU HF reloads) should enable it to avoid
rank-0 OOM.

The other ranks wait up to 1,800 seconds for the rank-0-only vanilla-HF reload by default. Set
`hf_reload_timeout_seconds` only when a documented large or CPU-offloaded reference can legitimately take longer;
this changes the synchronization timeout, not any numerical gate.

### Full-Logit Metrics and Profiles

Phases 0, 2, 3, and 5 compare every vocabulary logit for every prompt token. A version-controlled snapshot of the
long-form finetuning guide is tokenized with each model's tokenizer, then truncated to `parity_sequence_length` tokens
(default 2048; 1K-4K is the recommended range). The snapshot contains more than 6,000 words and is protected by a
checked SHA-256 digest, so a 4K test uses stable, unique document content rather than a repeated short prompt. The
harness fails with an actionable error instead of repeating content if a requested length exceeds the tokenized
document. Pipeline-parallel runs resize their stage activation buffers to the configured parity length; reduce the
length only when a model has a documented memory limit.

Parity forwards through AutoModel's shared `FlexAttention` wrapper use static compilation and fixed 64-by-64
query/key tiles. A separate compiler entry point keeps training's recompilations out of the parity cache budget;
full-graph compilation raises instead of silently falling back to unfused attention. The trained reference and
reloaded model therefore use the same attention policy even when training has generalized shapes or autotuned
different kernels. This temporary override also applies to AutoModel
source-parity forwards and is restored afterward; training, native resume, other attention backends, and vanilla-HF
attention retain their normal execution. It improves reload consistency without guaranteeing bitwise equality
across different topologies or closer agreement with HF. Existing numerical thresholds still apply.

For a diagnosed cross-framework instability, `cross_framework_gate_sequence_length` can gate Phases 0 and 3 on a
prefix of the same long forward. It does not launch a shorter forward: the harness still runs and reports all
`parity_sequence_length` tokens, while mean KL, p95 KL, and cosine use the configured prefix for pass/fail. Phase 2,
Phase 5, repeatability records, and native resume keep their full-sequence behavior. Use this only when evidence has
localized the full-sequence tail to a framework-sensitive numerical path, such as near-tied routed-MoE decisions;
do not use it as a general substitute for fixing a model or selecting the appropriate tolerance profile.

`capture_router_diagnostics: true` additionally records the full-sequence vanilla-HF and AutoModel router logits,
correction biases, and actual expert selections during Phase 0 for GLM 4.7 Flash. Its concise CI summary focuses on
layers 1-5: route-flip context, large-margin flips outside the measured score-noise band, and whether replacement
experts systematically follow correction bias. Flip counts never gate because a stable MoE can flip many near ties.
The full report also groups final-token KL by flipped-layer count, separating the zero-flipped-layer empirical floor
from the routed tail. Raw captures and JSON evidence live under `.checkpoint_robustness/router_diagnostics/` and are
embedded in the schema-v3 Phase 0 parity record. The option is model-specific and off by default because it retains
router tensors until the forward finishes; unsupported model families and pipeline-parallel runs fail explicitly
when it is enabled because global rank 0 can observe only its local pipeline stage.

When `cross_framework_gate_sequence_length` is shorter than `parity_sequence_length`, the harness automatically runs
the vanilla-HF reference at the gate length and reports `KL(HF_full[:gate_length] || HF_gate_length)` beside both the
Phase 0 source and Phase 3 export-reload comparisons. No separate opt-in is required for this standing measurement.
The optional `shape_diagnostic.sweep_lengths` mapping adds Phase 0 onboarding or kernel-upgrade calibration points,
all using prefixes of the same SHA-checked fixed document. With router capture enabled, each Phase 0 point also reports
self-flip counts and the final-token mean KL for tokens that flip in at least 11 layers; that amplification cost, not
raw flip frequency, distinguishes sensitive GLM behavior from stable routed MoEs such as Qwen. Bitwise-zero points are
labeled `same_kernel_regime_not_probing`, not evidence of general shape stability. Shape diagnostics are informational,
print one concise CI line, and store full evidence under `.checkpoint_robustness/shape_diagnostics/` and in each
schema-v3 parity record. Calibration sweeps add one vanilla-HF forward per unique length.

Every comparison reports mean, p95, and max per-token `KL(reference || candidate)`; mean, p95, and max per-token
Jensen-Shannon divergence (natural log, bounded by `ln(2)`); whole-tensor cosine similarity; and mean/max absolute
logit difference. The full record is saved under `<checkpoint_dir>/.checkpoint_robustness/parity_metrics/`, while a
one-line `CHECKPOINT_PARITY_METRICS <json>` summary is printed for CI log consumers. When full shape or router evidence
is embedded, the summary omits that bulky evidence and includes the complete artifact path instead. Named profiles
gate mean KL, p95 KL, and cosine similarity.
JSD, max KL, and absolute logit differences remain diagnostics, allowing their usefulness to be evaluated without
changing pass/fail policy. Record schema version 3 keeps `metrics` as the full-sequence record and adds `gate_metrics`,
`gate_sequence_length`, and explicit full-sequence failure diagnostics. Schema version 2 introduced `mean_jsd`,
`p95_jsd`, and `max_jsd`; those metric fields retain their meaning.

Each vanilla-HF reference is forwarded twice through the same loaded model. The resulting `hf_source_self_repeat`
or `hf_export_self_repeat` record is informational and distinguishes cross-framework drift from an unstable reference.
Phase 1 likewise always emits an informational `automodel_reference_self_repeat` record. Phase 2 emits
`automodel_reload_self_repeat` for the `relaxed` profile, an informational reload gate, or a reload
comparison that exceeds its active thresholds. This keeps the dense passing path to one additional AutoModel forward
while capturing both sides of the repeatability diagnosis for sensitive or failing configurations.

| Self-repeat record | What it measures |
|--------------------|------------------|
| `hf_source_self_repeat` | Repeatability of the original loaded HF checkpoint. |
| `automodel_reference_self_repeat` | Repeatability of the trained Phase 1 AutoModel reference. |
| `automodel_reload_self_repeat` | Repeatability of the independently reloaded Phase 2 AutoModel. |
| `hf_export_self_repeat` | Repeatability of the exported checkpoint reloaded in vanilla HF. |

All self-repeat records have `enforced: false`: they cannot fail the job, select a profile, or change an active
threshold. Use their logged JSON metrics for offline diagnosis and profile calibration. If a primary reload comparison
is large while both relevant self-repeat comparisons are small, investigate checkpoint/load correctness. If a
self-repeat comparison is already large, the model or reference execution is itself numerically variable and the
primary comparison includes that variability.

| Profile | Same implementation mean / p95 / cosine | Cross-framework mean / p95 / cosine | Cross-topology mean / p95 / cosine |
|---------|-----------------------------------------|---------------------------------------|-------------------------------------|
| `strict` | `1e-7` / `1e-6` / `0.999999` | `1e-4` / `1e-3` / `0.9999` | `1e-6` / `1e-5` / `0.99999` |
| `standard` (default) | `3e-3` / `1.2e-2` / `0.999` | `6e-3` / `3e-2` / `0.998` | `6e-3` / `3e-2` / `0.998` |
| `relaxed` | `2e-2` / `5e-2` / `0.995` | `2.5e-2` / `1e-1` / `0.99` | `2e-2` / `5e-2` / `0.995` |
Use `strict` for deterministic same-kernel paths and `standard` for dense models and numerically stable MoE paths.
Reserve `relaxed` for demonstrated discontinuous distributed behavior, normally expert-parallel MoE routing, and
document the evidence in the recipe. Model size, TP/PP, or MoE status alone does not justify it. A dense model that
exceeds `standard` should be investigated. `parity_tolerance_profile` is the fallback for every comparison. If only
one verified comparison needs another shared profile after exact checkpoint-state and within-process repeatability
checks pass, select it with `parity_tolerance_profile_overrides`; every unspecified comparison retains the fallback.
Use `parity_threshold_overrides` only when that comparison also exceeds the closest shared profile, and override only
the necessary gate. Every unspecified metric remains inherited from the active comparison profile.
The comparison class is selected by the harness. For every profile, a cross-topology comparison is never stricter
than the same-implementation comparison because changing topology adds a numerical variation source.

```yaml
parity_tolerance_profile: standard
parity_tolerance_profile_overrides:
  hf_reload: relaxed
```

The global `standard` line above is optional because it is the default. Supported comparison names are `source_load`,
`automodel_reload`, `hf_reload`, and `cross_tp`. Phase 4 uses the separate `resume_tolerance_profile` because it gates
the restored training loss trajectory rather than full-logit metrics.

For a measured exception that exceeds even its selected comparison profile:

```yaml
parity_tolerance_profile: relaxed
parity_threshold_overrides:
  automodel_reload:
    mean_kl: 0.04
    cosine_similarity: 0.99
```

Supported metric names are `mean_kl`, `p95_kl`, and `cosine_similarity`. Numeric overrides are exceptional calibration
escape hatches, not additional profiles. JSD and max KL remain diagnostic and cannot be overridden.

Legacy positive `check_*` controls, generic numeric cosine fields, and max-KL threshold fields are no longer accepted.
All live recipes use default-on phases, semantic `skip_*` controls, and named profiles. The optional structured
profile and numeric override mappings remain available for measured one-model exceptions.

### Explicit HF reference precision

`ci.checkpoint_robustness.hf_reference_compute_fp32: true` promotes sensitive operations in the test's HF
reference alongside the existing FP32 tensor-loading treatment. It currently supports Mistral4 RMSNorm, RoPE,
router scoring, and expert accumulation, and rejects models without Mistral4 routers. It runs the original HF algorithms
with FP32 normalization through the norm-weight multiply, FP32 rotary tables/rotation, FP32 router softmax/selected
weights, and FP32 expert accumulation. Projections, activations, and checkpoint storage retain their native dtypes;
this does not load the whole model in FP32.

These choices are corroborated by vLLM's CUDA RMSNorm, FlashInfer DeepSeek RoPE, fused top-k, and CUDA expert-sum paths at
[vLLM 9dd969d](https://github.com/vllm-project/vllm/tree/9dd969da096e37256ee37e24f6a4689d860f39ce).
The native vLLM fallback paths can differ; this is not a claim of bitwise equivalence to every inference backend.

The harness applies the adjustment to source and export-reload forwards, repeats, and shape diagnostics. It preserves
existing device-map wrappers and restores instance forwards after success or failure. HF's rotary free functions are
patched only during the wrapped attention call and restored before the sequential harness evaluates another model.
Omitting the option or setting it to false retains native HF computation. Enabling it logs a modified-reference
message. The adjustment lives entirely in the test harness; other model families require separate validation before
opting in. Source and reload thresholds remain enforced, independently of reference precision.

Retrieval checkpoint robustness uses the same phase contract for Phases 1–4. Because a biencoder produces embeddings
rather than language-model logits, its Phase 2 AutoModel reload gates the selected profile's same-implementation
cosine threshold, and its Phase 3 vanilla-HF reload gates the cross-framework cosine threshold. KL gates do not apply
to embedding outputs. Retrieval profile and numeric override mappings therefore support only `automodel_reload` and
`hf_reload`; retrieval currently has no Phase 0 source-load or Phase 5 cross-TP comparison.

### Phase Controls

| Field | Effect |
|-------|--------|
| `skip_source_load_parity: true` | Skip all of Phase 0. |
| `skip_source_load_logit_parity: true` | Keep the Phase 0 HF load/forward smoke and report full metrics, but make source-vs-AutoModel logit parity informational. |
| `skip_automodel_reload_logit_parity: true` | Keep the Phase 2 reload, forward smoke, and PEFT fingerprints, but make its logit metrics informational. |
| `skip_hf_reload: true` | Skip all of Phase 3, including its load and forward smoke. |
| `skip_hf_reload_logit_parity: true` | Keep the Phase 3 load, forward smoke, and PEFT fingerprints, but make its logit metrics informational. |
| `skip_resume: true` | Skip Phase 4. |
| `deterministic_algorithms: true` | Run every LLM or VLM phase under strict `torch.use_deterministic_algorithms(True)` and require bitwise-equal gradients at the first resumed step of Phase 4. |
| `cross_tp_size: N` | Enable Phase 5 with tensor-parallel size `N` for dense models. |
| `process_isolation: false` | Use the legacy single-process lifecycle as a compatibility fallback. |

Removed fields map to the current contract as follows: omit `check_source_load_parity`, `check_hf_reload`, and
`check_resume` to keep their phases enabled; use `skip_source_load_parity`, `skip_hf_reload`, or `skip_resume` to
disable one. Use `skip_automodel_reload_logit_parity` and `skip_hf_reload_logit_parity` instead of their shorter legacy
aliases. Replace generic or phase-specific legacy KL/cosine thresholds with `parity_tolerance_profile` and, when only
one comparison needs a different shared profile, `parity_tolerance_profile_overrides`. Use
`parity_threshold_overrides` only for a measured exception that does not fit a shared profile.

`ci.time` must cover both finetune and robustness. Resume adds one short restored continuation; it no longer launches a
separate fresh baseline.

## How To

### Run a Recipe in the Nightly or Release Scope

1. Create recipe YAML under `examples/{test_folder}/{model_family}/`
2. Add `ci:` section with `nemo_ci_schedule`, `cluster_tag`, `recipe_owner`, `time`, and `nodes` (use `nodes: 1` for single-node)
3. Set `nemo_ci_schedule: nightly,release` to run it in both scopes, or `nightly` or `release` for one

### Enable Checkpoint Robustness

1. Add `checkpoint_robustness:` under `ci:` and set `tokenizer_name` when the model does not use the default Llama tokenizer IDs
2. Increase `ci.time` per the guidelines below
3. For large vanilla-HF loads, consider `hf_device_map_auto: true`; add a `skip_*` field only with a documented blocker

### Enable vLLM Deploy

1. Add `vllm_deploy: true` under `ci:`
2. Robustness must also be enabled (vLLM test loads from the robustness checkpoint)
3. For large models that need more than 10 minutes to load, set `vllm_deploy_time`

### Add a New Test Folder

1. Create `examples/{new_folder}/` with recipe YAMLs
2. Create `configs/{new_folder}/override_recipes.yml`, plus `convergence_recipes.yml` for convergence recipes
3. For the nightly and release scopes, add the folder and its `examples/` path to `NEMO_CI_SCHEDULE_FOLDERS` in `utils/generate_ci_tests.py`
4. Create `golden_values/{new_folder}/`
5. Add a CI job template for the new folder in the CI template file
6. Verify with `generate_ci_tests.py --test-folder {new_folder} --scope nightly`

### Exempt a Recipe

To keep a recipe out of the nightly and release runs only, set `ci.nemo_ci_schedule: skipped`. Exemptions also apply to
performance runs from `ci.perf_testing`. To exempt a recipe, edit `configs/{test_folder}/override_recipes.yml`:

```yaml
exempt_models:
  - model_family           # Skips all recipes under this folder

exempt_configs:
  config_stem:
    reason: "Description, PIC: @owner, issue#"

known_issue:
  - config_stem            # allow_failure instead of blocking
```

## Time Allocation Guidelines

`ci.time` covers the entire SLURM job: finetune, robustness (if enabled), model downloads, setup, and teardown.

| Model Size | Finetune Only | Robustness (`skip_resume`) | Robustness (full) |
|------------|---------------|--------------------------------|-------------------|
| < 2B | 10 min | 15 min | 15 min |
| 2-5B | 12 min | 15 min | 20 min |
| 5-10B | 18 min | 25 min | 25-30 min |
| 10-20B | 22 min | 30 min | 35 min |
| 20-50B | 35 min | 45 min | 45 min |
| 50B+ | 50 min | 60 min | 60 min |

MoE models, multi-node jobs, and convergence scope (auto 2x) may need additional time. vLLM deploy runs as a separate job and does not consume finetune time.
