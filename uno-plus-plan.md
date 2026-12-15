# Uno-Plus Support Plan for NeMo AutoModel

## Status on `kashif/feat/uno-plus`

Dense training landed in `049bb406c`. Merge `be6a51b25` incorporated upstream `477485c60`. Commit `b98b0641a` corrected confidence normalization and added checkpoint coverage.

- **CPU verification** — The dLLM recipe, loss, mask and module matcher suites passed 367 tests with 3 skips. Both rectifier variants trained and exported. The disk round trip checks auxiliary weights, optimizer moments, scheduler state and the last reset step.
- **GPU verification pending** — The two-rank test is implemented. This host has zero CUDA devices. Run `bash tests/functional_tests/dllm/L2_DLLM_Uno_Plus_Smoke.sh` on a two-GPU host before declaring distributed parity.
- **Serving** — Select `dllm.rectifier.head_type: vanilla` for the sibling SGLang runtime. Training supports gated heads too. The [sibling loader](../uno-plus/sglang/python/sglang/srt/speculative/uno_rectifier.py#L415-L453) rejects gated heads and reads only the rectifier files. Confidence files are separate training exports.
- **Phase 2** — MoE and tensor parallelism remain open.

---

## 1. Baseline before the Uno-Plus changes

### What is already solid
- **Strategy plumbing**: [`UnoStrategy`](nemo_automodel/recipes/dllm/strategy.py#L578-L768) cleanly extends `IDLMStrategy` inside [`DiffusionLMSFTRecipe`](nemo_automodel/recipes/dllm/train_ft.py#L132-L242) without polluting the base recipe.
- **Per-token LoRA gating**: [`lora_token_gate`](nemo_automodel/components/_peft/lora.py#L832-L878) wraps both forward and backward (so activation-checkpoint recompute sees the same gate), is tested under FSDP2 ([`test_lora_token_gate_fsdp2.py`](tests/functional_tests/hf_peft/test_lora_token_gate_fsdp2.py#L1-L181)), and [`_fusible`](nemo_automodel/components/_peft/lora_mlp.py#L340-L375) correctly disables the fused LoRA-MLP path when a gate is active.
- **Loss & curriculum**: [`UnoDistillLoss`](nemo_automodel/components/loss/dllm_loss.py#L1472-L1565) computes checkpointed chunked full-L1 TV and reverse KL (reusing `KDLoss` with swapped args), and the per-sample corruption seeding in [`train_ft.py`](nemo_automodel/recipes/dllm/train_ft.py#L84-L129) is topology-independent and resume-safe.
- **Clean PEFT export**: Checkpointing saves standard HF PEFT adapters via [`PeftAddon`](nemo_automodel/components/checkpoint/addons.py#L340-L428).

### Gaps identified in the original implementation

1. **LoRA gate is turned ON for prompt tokens in the `x_t` half**
   - In [`UnoStrategy._forward_context`](nemo_automodel/recipes/dllm/strategy.py#L740-L752), `noisy_half = torch.ones_like(noisy_input_ids, dtype=torch.bool)` activates LoRA for *all* `L` positions of `x_t`, including clean prompt tokens (`loss_mask == 0`).
   - In `../uno-plus` ([`dense.py`](../uno-plus/xllm/training/dense.py#L1000), [`mova.py`](../uno-plus/xllm/training/mova.py#L1220)), `lora_mask[b, :valid_len] = row_target_mask` gates LoRA strictly to **supervised response tokens only**. On blocks straddling a prompt/response boundary, gating LoRA on prompt tokens mismatches base-model prefill at inference and leaks adapter gradients into prompt positions.
2. **Uniform noise draws from `[0, max(input_ids) + 1)` with a per-microbatch host sync**
   - [`UnoStrategy.pre_step`](nemo_automodel/recipes/dllm/strategy.py#L706) sets `self._noise_high = int(batch["input_ids"].max()) + 1`. This forces a GPU→CPU sync every microbatch and skews the uniform noise distribution whenever `local_batch_size=1` doesn’t hit the top of the vocab.
   - `../uno-plus` draws uniformly over `[0, tokenizer.vocab_size)` ([`dense.py`](../uno-plus/xllm/training/dense.py#L1635), [`mova.py`](../uno-plus/xllm/training/mova.py#L2095)), matching inference-time draft noise.
3. **Full `[B, 2L, V]` logits materialization (OOM + blocks rectifier & confidence head)**
   - [`IDLMStrategy.forward_backward`](nemo_automodel/recipes/dllm/strategy.py#L518-L528) calls `model(...)` which runs `lm_head` over all `2L` tokens (prompt + padding + both halves) before `UnoDistillLoss` indexes `[supervise]`. At 4K–16K context (`2L = 8K–32K`, `V ≈ 152K`), this wastes gigabytes of activation memory.
   - Both `../uno` ([`trainer.py`](../uno/training/trainer.py#L211-L247)) and `../uno-plus` ([`dense.py`](../uno-plus/xllm/training/dense.py#L1679-L1869)) run the decoder backbone for **post-norm hidden states** and project only the supervised `(noisy, clean)` rows in checkpointed chunks through `lm_head`.
   - For Uno-Plus, accessing post-norm hidden states before `lm_head` is **strictly required** by the gated rectifier and `AcceptRatePredictor` (confidence head).
4. **SDPA dense mask default + native Automodel `FlexAttention` gap**
   - [`qwen3_8b_uno.yaml`](examples/dllm_sft/qwen3_8b_uno.yaml#L56) uses `attn_implementation: sdpa` (dense `[B, 1, 2L, 2L]` mask), which will OOM at Uno-Plus’s 16K sequence length. [`create_idlm_block_mask`](nemo_automodel/components/attention/idlm_mask.py#L84-L124) already supports HF `flex_attention`, **but**:
     - It does not support Uno-Plus’s `draft_window` (context trimming).
     - Automodel’s native models (e.g. [`Qwen3MoeModel`](nemo_automodel/components/models/qwen3_moe/model.py#L75-L97)) use `BackendConfig(attn="flex")`, whose [`FlexAttention`](nemo_automodel/components/attention/flex_attention.py#L58-L127) ignores external `BlockMask` inputs, and `Block.forward` computes `padding_mask = attention_mask.bool().logical_not()` when `padding_mask is None` (which breaks on a 4D mask or `BlockMask`).
5. **No TP (`tp_size > 1`) or MoE-LoRA support**
   - [`UnoStrategy.setup_extra`](nemo_automodel/recipes/dllm/strategy.py#L666-L667) rejects `tp_size > 1`; [`LinearLoRA._gated_lora_forward`](nemo_automodel/components/_peft/lora.py#L447-L448) rejects `DTensor`; and [`lora_token_gate`](nemo_automodel/components/_peft/lora.py#L866-L867) rejects all `GroupedExperts*LoRA` modules.
6. **Missing acceptance-rate diagnostics**
   - `UnoDistillLoss` logs only scalar `tv`, whereas `../uno-plus` ([`dense.py`](../uno-plus/xllm/training/dense.py#L533-L578)) and Automodel’s own DSpark loss ([`dspark/loss.py`](nemo_automodel/components/speculative/dspark/loss.py#L115-L172)) log per-position maximal-coupling acceptance proxy `1 - 0.5 * L1(p, q)` and expected acceptance length `tau`.
7. **Brittle curriculum check**: [`UnoStrategy.setup_extra`](nemo_automodel/recipes/dllm/strategy.py#L670) hard-reads `dataset.seq_length`, which fails if a dataset uses a different length key or variable-length / pre-tokenized shards.

---

## 2. Uno-Plus Features Mapped to Existing Automodel APIs & Helpers

Several core Uno-Plus building blocks already exist verbatim in `nemo_automodel/components/speculative/`:

| Uno-Plus Feature | Reference in `../uno-plus` | Automodel-Native Reuse / Extension |
|---|---|---|
| **Causal / Markov Rectifier Head** (`vanilla` & `gated`) | [`rectifier.py`](../uno-plus/xllm/modules/rectifier.py#L28-L80) | **Reuse directly**: [`VanillaMarkov`](nemo_automodel/components/speculative/dspark/markov_head.py#L21-L102), [`GatedMarkovHead`](nemo_automodel/components/speculative/dspark/markov_head.py#L104-L134), and [`build_markov_head`](nemo_automodel/components/speculative/dspark/markov_head.py#L296-L320). Identical architecture and parameter names (`markov_w1.weight`, `markov_w2.weight`, `gate_proj.*`) — matches SGLang’s [`load_uno_rectifier`](../uno-plus/sglang/python/sglang/srt/speculative/uno_rectifier.py#L415-L459). |
| **Acceptance Confidence Head** | [`rectifier.py`](../uno-plus/xllm/modules/rectifier.py#L82-L90), [`dense.py`](../uno-plus/xllm/training/dense.py#L1778-L1804) | **Reuse directly**: [`AcceptRatePredictor`](nemo_automodel/components/speculative/dspark/common.py#L55-L61) (exact same `self.proj = nn.Linear(input_dim, 1)`) + acceptance diagnostics pattern from [`dspark/loss.py`](nemo_automodel/components/speculative/dspark/loss.py#L96-L172). |
| **Self-Generated Rollouts Data** | [`prepare_mova_ot3_arrow.py`](../uno-plus/README.md#L212-L218) | **Reuse directly**: [`regenerate.py`](nemo_automodel/components/speculative/regenerate.py#L15-L48) already regenerates assistant turns from an SGLang target server into resumable Parquet shards with `messages` consumed directly by `ChatDataset(unshifted=True)`. |
| **Skip-Layer LoRA** (`lora_skip_layer_ids`) | [`config.py`](../uno-plus/xllm/config.py#L23-L57), [`uno_lora.py`](../uno-plus/sglang/python/sglang/srt/speculative/uno_lora.py#L147-L179) | **Extend `PeftConfig` + `ModuleMatcher`**: allow `exclude_modules` to filter `target_modules` (currently mutually exclusive in [`module_matcher.py`](nemo_automodel/components/_peft/module_matcher.py#L127-L130)) and/or add `skip_layers` (e.g. `list[int]` or range string `"1,3,10-20"`). [`PeftAddon._extract_target_modules`](nemo_automodel/components/checkpoint/addons.py#L706-L813) *already* exports exact layer-qualified `target_modules`, so SGLang automatically detects skipped layers. |
| **Staged & Balanced Block Schedules + Per-Stage Optimizer/LR Reset** | [`dense.py`](../uno-plus/xllm/training/dense.py#L185-L266), [`dense.py`](../uno-plus/xllm/training/dense.py#L2463-L2474) | **Extend `UnoStrategy` + recipe hook**: support `staged` (equal step divisions over `block_size_choices`), `balanced` (stateless per-cycle shuffled block sizes), and existing token-budget `stages`. On `reset_optimizer_each_stage=True`, rebuild via Automodel’s `cfg.optimizer.build(...)` + `LRSchedulerConfig.build(...)` (which already preserve per-group `lr_mult`/`wd_mult` via [`scheduler.py`](nemo_automodel/components/optim/scheduler.py#L31-L55)). |
| **Draft Attention Window (Context Trimming)** | [`mova.py`](../uno-plus/xllm/training/mova.py#L1290-L1295), [`uno_draft_window.py`](../uno-plus/sglang/python/sglang/srt/speculative/uno_draft_window.py#L1-L87) | **Extend `idlm_mask.py`**: add `draft_window: int = 0` to `create_idlm_sdpa_mask` and `create_idlm_block_mask`, constraining `m_obc` by `(q_pos - kv_pos) <= draft_window` while leaving `m_bd` and `m_bc` untouched. |
| **MoE Support** (frozen router bias, token-gated / shared expert LoRA, router KL) | [`mova.py`](../uno-plus/xllm/training/mova.py#L248-L262), [`router.py`](../uno-plus/xllm/modules/moe/router.py#L23-L147), [`lora_sharded.py`](../uno-plus/xllm/lora_sharded.py#L698-L855) | - **Frozen router bias**: already supported via `MoEConfig(gate_bias_update_factor=0.0, force_e_score_correction_bias=True)` ([`moe/layers.py`](nemo_automodel/components/moe/layers.py#L314-L322)).<br>- **Token-gated & shared expert LoRA**: extend [`GroupedExpertsLoRA`](nemo_automodel/components/_peft/lora_experts.py#L90-L568) / `GroupedExpertsDeepEPLoRA` with `_lora_token_gate` + an optional shared-across-experts adapter mode (plus optional tying with `MoE.shared_experts`).<br>- **Router KL**: add a lightweight `ContextVar` / hook on [`Gate._route_scores`](nemo_automodel/components/moe/layers.py#L423-L549), mirroring how [`RouterReplay`](nemo_automodel/components/moe/layers.py#L338) already attaches cleanly to `Gate`. |
| **Tensor Parallelism (`tp_size > 1`)** | [`total_variation.py`](../uno-plus/xllm/modules/model_parallel/total_variation.py#L34-L109), [`rectifier.py`](../uno-plus/xllm/modules/rectifier.py#L31-L69) | - Extend `LinearLoRA._gated_lora_forward` for `DTensor` inputs/weights.<br>- Add vocab-parallel TV in `UnoDistillLoss` following [`KDLoss._kl_forward_tp`](nemo_automodel/components/loss/kd_loss.py#L101-L144) (`Shard(-1)` auto-detection).<br>- Shard `markov_w2` column-wise (`ColwiseParallel`) and sync replicated `markov_w1`/`gate_proj` grads via Automodel’s existing [`synchronize_tp_replica_gradients`](nemo_automodel/recipes/dllm/train_ft.py#L555). |
| **Asymmetric Draft-Only INT4 Quantization** | [`uno_draft_quant.py`](../uno-plus/sglang/python/sglang/srt/speculative/uno_draft_quant.py#L1-L10), [`uno_lora.py`](../uno-plus/sglang/python/sglang/srt/speculative/uno_lora.py#L66-L138) | **No training changes required**: in `../uno-plus`, draft-only INT4 is strictly inference-side W4A16 PTQ (Humming group-128 over folded `[W; A]`) inside SGLang. Exporting clean PEFT adapters (including skipped layers) + rectifier artifacts is all Automodel needs to provide. |

---

## 3. Recommended Automodel-Idiomatic Architecture

Following [`AGENTS.md`](AGENTS.md) and [`CODING_GUIDELINES.md`](CODING_GUIDELINES.md) (typed configs with `build(...)`, strict component boundaries for `import-linter`, no model-name branching in shared components, no reflection):

### A. Typed Configs at the Recipe Boundary
Replace ad-hoc `dllm_cfg.get(...)` dict probing in `UnoStrategy` with typed dataclasses (either under `nemo_automodel/recipes/dllm/uno_config.py` or a dedicated typed `UnoConfig` parsed in `DiffusionLMSFTRecipe.setup()`):
- `UnoBlockScheduleConfig`: `block_length` vs `block_curriculum` (`stages`, `schedule: Literal["token_budget", "staged", "balanced"]`, `choices`, `choice_seed`, `reset_optimizer_each_stage`).
- `UnoRectifierConfig`: `head_type: Literal["none", "vanilla", "gated"]`, `rank: int = 256`, `seed: int = 42`, with `.build(vocab_size, hidden_size, device, dtype)` delegating to `build_markov_head(...)` from `components/speculative/dspark/markov_head.py`.
- `UnoConfidenceConfig`: `alpha: float = 0.0`, `with_rectifier: bool = True`, `detach_features: bool = True`, `seed: int = 42`, with `.build(hidden_size, markov_rank, device, dtype)` delegating to `AcceptRatePredictor` from `components/speculative/dspark/common.py`.
- `draft_window: int = 0`, `router_kl_weight: float = 0.0`, `router_kl_temperature: float = 1.0`, `loss_chunk_size: int = 1024`, `gate_prompt_tokens: bool = False` (defaulting to Uno-Plus’s response-only LoRA gate, optionally keeping backward compatibility).

> **Component-boundary note**: `import-linter` forbids `components/` modules from importing each other. Because `recipes/dllm/` is a recipe layer, it is legally allowed to compose `components/_peft`, `components/speculative/dspark`, `components/attention`, `components/loss`, and `components/checkpoint` directly. Keep `UnoDistillLoss` in `components/loss/dllm_loss.py` free of `speculative` imports by passing already-computed/callable head projections or keeping the chunked hidden→logit+rectifier+confidence+TV closure cleanly typed via a `Protocol`.

### B. Selective Chunked Hidden-State Projection + Rectifier & Confidence Head Math
Instead of running `lm_head` over all `2L` tokens in `IDLMStrategy.forward_backward`:
1. Obtain post-final-RMSNorm hidden states `[B, 2L, D]` directly from the decoder body (e.g., via `model.model(...)` / `get_decoder()` with a clean typed helper or `output_hidden_states=True` while bypassing `lm_head` via `logits_to_keep=0` where supported, or a small protocol on the causal LM).
2. Gather only supervised `(noisy_hidden, clean_hidden)` rows `[N_sup, D]`, along with:
   - `previous_ids = clean_input_ids[supervise]` (at unshifted position `i`, `clean_input_ids[:, i]` is the token immediately preceding the predicted token `i + 1`),
   - `block_pos = pos_indices[supervise] % block_size`,
   - `rectifier_active = (block_pos < block_size - 1) & next_supervised[supervise]` (matching [`dense.py`](../uno-plus/xllm/training/dense.py#L1848-L1851) and [`mova.py`](../uno-plus/xllm/training/mova.py#L2322): last slot of a block is never rectified).
3. Run chunked checkpointed projection over `N_sup` in chunks of `loss_chunk_size`:
   - `student_logits = lm_head(noisy_chunk)` (plus `rectifier.compute_step_bias(prev_ids_chunk, noisy_chunk) * rectifier_active_chunk[:, None]` when enabled),
   - `with torch.no_grad(): teacher_logits = lm_head(clean_chunk)` (base `lm_head` is frozen; no `disable_lora` needed unless `lm_head` was adapted, which `patch_linear_module` already guards against),
   - `tv_per_token = _total_variation_rows(student_logits, teacher_logits)` (exact full L1 in fp32),
   - Define `supervise = answer_mask & valid_mask`. A pair is eligible when both adjacent positions are supervised in the same row. The terminal position has no successor. Rectification also excludes the last slot of each block.
   - When `confidence_head` is enabled:
     - `accept_target = (1.0 - 0.5 * tv_per_token.detach()).clamp(0.0, 1.0)`
     - `conf_features = cat([noisy_chunk, rectifier.get_prev_embeddings(prev_ids_chunk)], dim=-1)` (if `with_rectifier`), `.detach()` if `detach_features=True`
     - `conf_loss = F.binary_cross_entropy_with_logits(confidence_head(conf_features).float(), accept_target, reduction="none")`
     - Mask BCE to eligible pairs and divide by the step-wide pair count reduced across microbatches and DP ranks, clamped to at least one. TV and KL keep their supervised-token denominator. See [reference normalization](../uno-plus/xllm/training/dense.py#L1921-L1926).
   - Accumulate per-block-position acceptance sums/counts (`accept_proxy_pos_k` and expected `tau`) for logging in `DiffusionLMSFTRecipe._run_train_optim_step` (similar to existing `_dflash_correct_per_pos_buffer`).

### C. Owning & Checkpointing Auxiliary Heads (`UnoAuxHeads` + `CheckpointAddon`)
This is the single most important Automodel design detail:
- **Do NOT attach `rectifier` / `confidence_head` as submodules on the base HF model.** If attached to the base model, [`PeftAddon`](nemo_automodel/components/checkpoint/addons.py#L531-L595) and [`stateful_wrappers.py`](nemo_automodel/components/checkpoint/stateful_wrappers.py#L116-L176) will treat them as `modules_to_save` inside `adapter_config.json` and `adapter_model.safetensors`, which breaks HuggingFace PEFT and SGLang `LoRAManager` because the base HF architecture has no `.rectifier` / `.confidence_head` attributes.
- **Instead, own them in a dedicated `UnoAuxHeads(nn.Module)` registered on the recipe/strategy:**
  1. `UnoStrategy.setup_extra` registers `recipe.uno_aux_state` before checkpoint restore. The recipe uses the standard optimizer and scheduler config builders, synchronizes replicated auxiliary gradients and clips them with the model gradients.
  2. `Checkpointer.add_addon(UnoHeadsAddon(...))` registers a rank-zero writer. It places these files alongside the PEFT adapter in `model/`.

     - `rectifier_config.json` (`{"type": "vanilla"|"gated", "rank": ..., "vocab_size": ..., "hidden_size": ...}`)
     - `rectifier_model.safetensors` (`markov_w1.weight`, `markov_w2.weight`, and `gate_proj.*` if gated)
     - `confidence_config.json` & `confidence_model.safetensors` (when confidence head is enabled)

### D. Skip-Layer LoRA in `PeftConfig` & `ModuleMatcher`
- In [`nemo_automodel/shared/peft_config.py`](nemo_automodel/shared/peft_config.py#L24-L51), add backward-compatible `skip_layers: list[int] | str | None = None` (or allow `exclude_modules` to compose with `target_modules` in [`ModuleMatcher`](nemo_automodel/components/_peft/module_matcher.py#L127-L171) — supporting both is clean and generally useful across Automodel).
- Parse range syntax like `"1,3,10-20"` into layer exclusions (matching `*.layers.<id>.*`) so users can simply write:
  ```yaml
  peft:
    _target_: nemo_automodel.components._peft.lora.PeftConfig
    target_modules: ["*_proj"]
    skip_layers: "1,3,5,7,9,11,13,15" # or exclude_modules: ["*.layers.1.*", ...]
    dim: 128
    alpha: 2048
  ```
- Because [`PeftAddon._extract_target_modules`](nemo_automodel/components/checkpoint/addons.py#L706-L813) already walks patched modules and emits exact layer-qualified names into `adapter_config.json`, SGLang’s `_uno_lora_skipped_layers` will detect and bypass (or rank-0 INT4-quantize) skipped layers automatically.

### E. Stage-Wise Optimizer / LR Reset
- Add a clean optional `on_step_begin(recipe)` hook on `DLLMStrategy` (or inside `UnoStrategy.pre_step` / `DiffusionLMSFTRecipe._run_train_optim_step` before backward):
  - When `reset_optimizer_each_stage=True` and `step` crosses a staged phase boundary (using the exact same deterministic phase-boundary formula as `staged_phase_start_steps` in `../uno-plus`), rebuild `recipe.optimizer` via `recipe.cfg.optimizer.build(...)` and `recipe.lr_scheduler` via `LRSchedulerConfig.build(...)` so Adam moments clear and LR warmup repeats cleanly for the new block size.
  - Persist `last_reset_step` in a small stateful tracker on the recipe so resuming exactly on or after a stage boundary never double-resets.

---

## 4. Phased Implementation Plan & Progress

### Phase 1 — Core Uno Fixes + Dense Uno-Plus
Works out of the box on Qwen3, Llama, K2-Horizon dense, etc., with FSDP2 + FlexAttention:

- [x] **LoRA gate & noise range fixes** ([`strategy.py`](nemo_automodel/recipes/dllm/strategy.py)):
  - Gate LoRA strictly on supervised response tokens (`noise_mask.bool()`), leaving prompt tokens in `x_t` on the frozen base model.
  - Draw uniform noise over `[0, tokenizer.vocab_size)` (falling back to model `vocab_size`, and microbatch max only when neither exists), removing per-microbatch GPU→CPU syncs.
  - Handle missing `dataset.seq_length` gracefully in `token_budget` curriculum validation.
- [x] **Selective chunked hidden-state projection** ([`dllm_loss.py`](nemo_automodel/components/loss/dllm_loss.py), [`strategy.py`](nemo_automodel/recipes/dllm/strategy.py)):
  - Call `model(..., logits_to_keep=1, output_hidden_states=True)` and gather `lm_head.weight` once per microbatch, projecting only supervised `(noisy, clean)` rows in checkpointed chunks via `UnoDistillLoss.forward_from_hidden(...)` (avoiding `[B, 2L, V]` logits materialization).
  - Structural `UnoRectifierProtocol` / `UnoConfidenceHeadProtocol` keeps `components/loss` free of cross-component imports.
- [x] **Causal Markov rectifier + acceptance confidence head + auxiliary export** ([`uno_config.py`](nemo_automodel/recipes/dllm/uno_config.py), [`checkpointing.py`](nemo_automodel/components/checkpoint/checkpointing.py), [`train_ft.py`](nemo_automodel/recipes/dllm/train_ft.py)):
  - Typed configs `UnoConfig`, `UnoBlockScheduleConfig`, `UnoRectifierConfig` (reusing `build_markov_head`), and `UnoConfidenceConfig` (reusing `AcceptRatePredictor`).
  - Owned outside the base HF model in `UnoAuxHeads` + non-`nn.Module` `UnoAuxTrainingState` (tracked by `BaseRecipe` with deferred post-`setup_extra` checkpoint restore, DP/CP gradient averaging, and joint global grad-norm clipping).
  - Registered `UnoHeadsAddon` via `Checkpointer.add_addon()` to emit `rectifier_config.json`, `rectifier_model.safetensors`, `confidence_config.json`, and `confidence_model.safetensors` alongside `adapter_model.safetensors`.
- [x] **Skip-layer LoRA** ([`peft_config.py`](nemo_automodel/shared/peft_config.py), [`module_matcher.py`](nemo_automodel/components/_peft/module_matcher.py), [`lora.py`](nemo_automodel/components/_peft/lora.py)):
  - Added backward-compatible `skip_layers: list[int] | str | None = None` (`parse_skip_layers`, supporting int lists and range specs like `"1,3,10-12"`) composing with `target_modules`, `exclude_modules`, and `match_all_linear` (preserving mutual exclusivity between `target_modules` and `exclude_modules`).
- [x] **Block schedules, stage-wise reset, draft window & acceptance diagnostics** ([`idlm_mask.py`](nemo_automodel/components/attention/idlm_mask.py), [`uno_config.py`](nemo_automodel/recipes/dllm/uno_config.py), [`strategy.py`](nemo_automodel/recipes/dllm/strategy.py), [`train_ft.py`](nemo_automodel/recipes/dllm/train_ft.py)):
  - Added `staged` and `balanced` schedules plus idempotent `reset_optimizer_each_stage` (tracked via `last_reset_step`).
  - Added `draft_window: int = 0` to `create_idlm_sdpa_mask` and `create_idlm_block_mask`.
  - Added per-position acceptance proxy (`uno_accept_proxy_pos_*`, `uno_accept_proxy_mean`), expected acceptance length (`uno_tau`), `uno_confidence_loss`, and dynamic-key remote log window averaging across changing block sizes.
- [x] **Example YAML & CPU unit tests**:
  - Added [`examples/dllm_sft/qwen3_8b_uno_plus.yaml`](examples/dllm_sft/qwen3_8b_uno_plus.yaml) (using `attn_implementation: flex_attention`).
  - Added unit tests in [`test_module_matcher.py`](tests/unit_tests/_peft/test_module_matcher.py), [`test_idlm_mask.py`](tests/unit_tests/attention/test_idlm_mask.py), [`test_dllm_loss.py`](tests/unit_tests/loss/test_dllm_loss.py), [`test_strategy.py`](tests/unit_tests/recipes/dllm/test_strategy.py), and [`test_uno_recipe_smoke.py`](tests/unit_tests/recipes/dllm/test_uno_recipe_smoke.py).
  - [CPU smoke test](tests/unit_tests/recipes/dllm/test_uno_recipe_smoke.py) covers vanilla and gated exports and compares vanilla candidate biases with the trained head.
- [x] Report Recall@16 averaged over answers with eligible pairs. Reduce confidence absolute error, signed bias, mean prediction and mean target over supervised pairs across ranks and microbatches.
- [x] Reject out-of-range LoRA skip-layer IDs before freezing parameters when the model exposes its depth.
- [x] Add the [two-GPU launcher](tests/functional_tests/dllm/L2_DLLM_Uno_Plus_Smoke.sh) and [resume test](tests/functional_tests/training/test_uno_smoke.py). The baseline runs six optimizer steps. A fresh process group restores after step three and crosses the second reset. Compare final LoRA and auxiliary weights with the uninterrupted run.
- [ ] Execute the two-GPU FSDP2 and FlexAttention test and record results. Check that the LM head is actually sharded and clipping is exercised.
- [ ] Run end-to-end SGLang generation with a vanilla adapter and compare acceptance and throughput with base Uno. Training `uno_tau` is an estimate.
- [ ] Profile peak memory and step time on Qwen3-8B, especially the full LM-head gather and `output_hidden_states=True`, before optimizing the projection path.

#### Optional Phase 1 Enhancements (from `../peft-mtp` / `../peft` review)
- [ ] Optional separate LR override for auxiliary heads (`rectifier` / `confidence` `lr`).
- [ ] Optional Latent Consistency MSE term (`lc_weight`) on post-norm hidden states in `forward_from_hidden`.
- [ ] Optional per-position exponential loss decay (`loss_decay_gamma`) over `block_pos`.
- [ ] Optional `use_gated_lora` export flag in `PeftAddon` once upstream HF PEFT’s `gated-lora` lands (keeping default off for SGLang compatibility).

---

### Phase 2 — MoE & Tensor-Parallel Uno-Plus (Not Started)
For Qwen3-MoE, DeepSeek, K2-Horizon-375B, etc.:

- [ ] Allow Automodel’s native [`FlexAttention`](nemo_automodel/components/attention/flex_attention.py#L58-L127) and native model blocks (e.g. `Qwen3MoeModel`) to accept an external `BlockMask` alongside explicit `padding_mask`.
- [ ] Extend [`GroupedExpertsLoRA`](nemo_automodel/components/_peft/lora_experts.py#L90-L568) / `GroupedExpertsDeepEPLoRA` with `_lora_token_gate` support and an optional `shared` expert-LoRA mode (plus optional tying with `shared_experts`), and lift the MoE-expert guard in `lora_token_gate`.
- [ ] Add a `ContextVar`-driven router-KL hook to [`Gate`](nemo_automodel/components/moe/layers.py#L423-L549) (parallel to `RouterReplay`) for `router_kl_weight` / `router_kl_temperature`, and enforce frozen `e_score_correction_bias` (`gate_bias_update_factor=0.0`) under Uno.
- [ ] Enable `tp_size > 1` by lifting the `DTensor` guard in `LinearLoRA._gated_lora_forward`, adding vocab-parallel TV & reverse KL to `UnoDistillLoss` (matching `KDLoss._kl_forward_tp`), column-sharding `rectifier.markov_w2` with `synchronize_tp_replica_gradients`, and lifting the `tp_size > 1` guard in `UnoStrategy.setup_extra`.
- [ ] Add MoE + TP Uno-Plus example YAML and multi-GPU distributed tests.
