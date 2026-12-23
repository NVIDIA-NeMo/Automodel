---
name: testing
description: "NeMo AutoModel tests: unit and functional layout, L0/L1/L2 tiers, running, adding, or disabling tests, and flaky tests. Use when adding, running, or debugging tests or choosing a tier."
---

# Testing

## Directory Layout

```
tests/
  unit_tests/          # fast, isolated, no GPU required
  functional_tests/    # GPU-required integration tests
  ci_tests/            # executed in CI pipeline only
```

Unit tests must be CPU-compatible. Functional tests require at least one GPU.
CI test scripts live in `tests/ci_tests/` and should not be run locally
unless reproducing a CI failure.

## Test Tiers

| Tier | Trigger | Blocking |
|---|---|---|
| L0 | Every PR | Yes — PR cannot merge if L0 fails |
| L1 | PRs with `needs-more-tests` label, scheduled | Yes |
| L2 | Scheduled only | Yes (when triggered) |

**Prefer unit tests over functional tests.** CI GPU resources are limited;
every functional test slot has a real cost.

## Running Tests Locally

### Unit Tests (CPU)

```bash
pytest tests/unit_tests/ -v
```

### Functional Tests (GPU Required)

```bash
pytest tests/functional_tests/ -v
```

These require at least one GPU. Mark GPU tests with:

```python
@pytest.mark.gpu
```

or:

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
```

## Triton autotuning

Each pytest session starts with empty Triton, TorchInductor, and CUDA compiler caches.
Tests and their Python workers share these scratch directories until the session exits.
By default, a Triton autotuned kernel launches the first configuration that survives its
input-dependent pruning. The kernel parity suite opts into native candidate benchmarking for every
test under `tests/functional_tests/kernel_parity/`. Elsewhere, apply the marker to opt in a test.

```python
@pytest.mark.triton_autotune
def test_kernel_candidate_selection():
    ...
```

For an entire invocation, use
`pytest --triton-autotune tests/functional_tests/context_parallel`.

## Adding a Unit Test

1. Place the file under `tests/unit_tests/<domain>/test_<name>.py`.
2. Keep configs tiny: small hidden dims, 1-2 layers, short sequences.
3. Run locally: `pytest tests/unit_tests/<your_test>.py -v`
4. If the test never uses CUDA (for example, Gloo ranks on CPU tensors), mark it
   `cpu_only`, or the whole module with `pytestmark = pytest.mark.cpu_only`.
   `L0_Unit_Tests_CPU` still runs it; the GPU unit-test shards skip it. Unlike
   `run_only_on("CPU")`, the marker does not skip local runs.

**No foreign `setattr` on config dataclasses in tests.** When applying
overrides via `setattr(config_obj, key, value)`, always guard first:

```python
if not hasattr(config_obj, key):
    raise ValueError(f"Config has no field '{key}'")
setattr(config_obj, key, value)
```

Setting a non-existent attribute silently creates a phantom field — the test
passes but the recipe fails for a real user.

## Adding a Functional Test

1. Place the test under `tests/functional_tests/`.
2. Functional tests are capped at **2 GPUs** in CI.
3. Set `CUDA_VISIBLE_DEVICES` explicitly for multi-GPU tests.

## Tips

- Keep unit test configs tiny: small hidden dims, 1-2 layers, short sequences.
- Set `CUDA_VISIBLE_DEVICES` explicitly when running multi-GPU tests locally.
- Never hand ranks a TCP port picked in advance (`MASTER_PORT` or `tcp://`):
  another process can take it first, and `init_process_group` fails with
  `EADDRINUSE`. Give `mp.spawn` workers
  `init_method=f"file://{tmp_path}/rendezvous"`, with one file per process
  group. Give a single in-process rank `store=dist.HashStore()`. Launch scripts
  with `torchrun --standalone`, not a fixed `--master_port`.
  `tools/lint_test_rendezvous.py` enforces this in CI.
- Never `pytest.importorskip` a `transformers` module that the pinned release
  lacks: the tests are skipped in every CI run and the model ships untested.
  Compare with checked-in reference outputs instead (see
  `tests/unit_tests/models/lfm3/fixtures/`). `tools/lint_transformers_pin.py`
  enforces this in CI.
