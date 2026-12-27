# Contributing To NeMo-Automodel

## Coding guidelines

Follow the [coding guidelines](CODING_GUIDELINES.md) when adding or modifying code.
Existing code is being refactored incrementally and may not yet comply. Agents
must also follow [AGENTS.md](AGENTS.md) and applicable contributor skills.

## Environment setup for Automodel

Common workflows used for setting up Automodel environment:

1. [Developing with Automodel container](#1-developing-with-automodel-container)
2. [Developing with UV sync/pip install](#2-developing-with-uv-syncpip-install)
3. [Developing with custom docker build](#3-developing-with-custom-docker-build)

### 1. Developing with Automodel container

The latest Automodel container can be found: [here](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-automodel)

The container can be run with the following docker command:

```bash
docker run --gpus all --network=host -it --rm --shm-size=32g nvcr.io/nvidia/nemo-automodel:26.10.00 /bin/bash
```

#### Mounting local Automodel directory into the container

To sync local Automodel directory into the container, mount the local directory into `/opt/Automodel` and override the installed Automodel repository.
Example docker command:

```bash
docker run --gpus all --network=host -it --rm -v <local-Automodel-path>:/opt/Automodel --shm-size=32g nvcr.io/nvidia/nemo-automodel:26.10.00 /bin/bash
```

Within the container, cd into `/opt/Automodel/` and update the pyproject.toml and uv.lock file by running the following command:

```bash
bash docker/common/update_pyproject_pytorch.sh /opt/Automodel
```

Finally, run uv sync to sync the container with the updated repository:

```bash
uv sync --locked --extra all --all-groups
```

> [!WARNING]
> Ensure `bash docker/common/update_pyproject_pytorch.sh /opt/Automodel` is executed. Without this command, uv sync will attempt to reinstall `torch`. This leads to errors relating to CUDA version mismatch, TE import failures, etc. This work around is required as uv cannot recognize the torch installed in the PyTorch base container.

### 2. Developing with uv sync/pip install

Uv sync and pip install are both supported in Automodel. Uv sync is the recommened path.

From the local Automodel directory run the following command:

```bash
uv sync --locked --extra all
```

The following optional dependencies are available, please see `[project.optional-dependencies]` section in [pyproject.toml](./pyproject.toml):

- cuda (all dependencies that require cuda)
- extra (additional dependencies for model coverage)
- fa (flash attention)
- delta-databricks
- moe
- vlm
- all (installs cuda, delta-databricks, extra and vlm)

Example, installing vlm dependencies:

```bash
uv sync --locked --extra vlm
```

### 3. Developing with custom docker build

For developers building a custom docker container with Automodel, please refer to Automodel's [Dockerfile](./docker/Dockerfile).

If [Nvidia PyTorch](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html) container is used as a base image, please review [Developing with Automodel container](#1-developing-with-automodel-container).

The image includes a pinned [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens)
build for GB200 (SM100) and GB300 (SM103). Pass `--build-arg MOK_ARCH=SM100` or
`--build-arg MOK_ARCH=SM103` to build for a single target. MoK recipes require
Blackwell GPUs; H100 GPUs are unsupported.
Outside the image, install it with `MOK_ARCH=ALL uv sync --extra mok` on Linux
with Python 3.12+, CUDA-enabled PyTorch 2.13+ and the matching CUDA 13 toolkit.
Use `MOK_ARCH=SM100` or `MOK_ARCH=SM103` for a single target. Run
`uv cache clean mixture-of-kittens` before switching architectures in an existing
installation, then add
`--reinstall-package mixture-of-kittens` to the sync command.

Command to build Automodel's Dockerfile:

```bash
# Set build arguments
export AUTOMODEL_INSTALL=all #(cuda, moe, vlm, ...)
export BASE_IMAGE=pytorch #(cuda, pytorch)

# Dependency install options [True, False]
export INSTALL_TE=True

docker build -f docker/Dockerfile \
    --build-arg AUTOMODEL_INSTALL=$AUTOMODEL_INSTALL \
    --build-arg BASE_IMAGE=$BASE_IMAGE \
    --build-arg INSTALL_MAMBA=$INSTALL_MAMBA \
    -t automodel --target=automodel_final .
```

## MoE Dependency

* Requires [cuDNN](https://developer.nvidia.com/cudnn-downloads?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=20.04&target_type=deb_network)

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install cudnn-cuda-12
pip install transformer-engine[pytorch]==2.8.0
# Flash-attn version should be selected to satisfy TE requirements
# https://github.com/NVIDIA/TransformerEngine/blob/v2.4/transformer_engine/pytorch/attention/dot_product_attention/utils.py#L108
pip install flash-attn==2.7.4.post1
```

## Development Dependencies

We use [uv](https://docs.astral.sh/uv/) for managing dependencies.

New required dependencies can be added by `uv add $DEPENDENCY`. If
`pyproject.toml` changes, update both lock files using the same flow as
[Generate Uv lock](./.github/workflows/uv-lock-generation.yml). This updates
the default `uv.lock`, then updates the PyTorch-container lock file with the
override dependencies from `docker/common/uv-pytorch.toml`. The PyTorch helper
rewrites `pyproject.toml` for locking, so the commands below save and restore
your intended `pyproject.toml` contents:

The workflow can update lock files automatically for same-repository PRs. For
PRs opened from forks, the workflow runs in check-only mode because it cannot
push fixes back to the fork. If the fork check fails, run this lock update flow
locally and include the generated lock files in your branch.

```bash
set -e

uv lock --check || uv lock

tmp_pyproject="$(mktemp)"
cp pyproject.toml "$tmp_pyproject"
mv uv.lock uv_main.lock
bash docker/common/update_pyproject_pytorch.sh "$PWD"
uv lock --check || uv lock
mv uv.lock docker/common/uv-pytorch.lock
mv uv_main.lock uv.lock
cp "$tmp_pyproject" pyproject.toml
rm "$tmp_pyproject"
```

Only commit your intended `pyproject.toml` changes plus the generated lock
files:

```bash
git add pyproject.toml uv.lock docker/common/uv-pytorch.lock
git commit -s -m "build: Adding dependencies"
git push
```

## Linting and Formatting

We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.

Installation:

```bash
pip install ruff
```

Format:

```bash
ruff check --fix .
ruff format .
```

Ruff does not cover every rule we enforce. `tools/lint_no_globals.py` rejects `globals()`
and its equivalents (module-scope `vars()`, `sys.modules[__name__].__dict__`,
`setattr(sys.modules[__name__], ...)`). These are usually used to swap a module-level
function so that another function picks up the replacement — a process-wide mutation that
changes behavior for every concurrent or nested caller. Pass the collaborator in, or expose
a method subclasses can override, instead. The one exception is the PEP 562 lazy-import
cache: `globals()[name] = attr` written directly inside a module-level `def __getattr__(name)`.
The check covers the same paths as Bandit (`app.py`, `nemo_automodel/`, `examples/`,
`scripts/`, `tools/`, `tutorials/`); `tests/` is excluded, as it is for Ruff. Run it with:

```bash
python tools/lint_no_globals.py
```

`tools/lint_transformers_pin.py` rejects references to a `transformers` module or name that
the pinned Transformers release lacks, in `nemo_automodel/` and `tests/`: imports (including
those under `TYPE_CHECKING` and inside functions) and dotted paths in string literals such as
`pytest.importorskip` targets. Model support must run on the pinned release, so a model it
does not ship needs a local config registered in `_CUSTOM_CONFIG_REGISTRATIONS` instead of a
newer Transformers. Run it in the project environment with:

```bash
python tools/lint_transformers_pin.py
```

`tools/lint_torch_compile.py` requires every `torch.compile` call outside `tests/` to pass
`options={"batch_invariant": True}`. Without it, each GPU times several launch configurations
of a reduction kernel on first use and keeps the fastest; they sum in different orders, so
ranks and runs round differently. `torch.compile` takes `mode` or `options`, not both: spell a
mode as `options={**torch._inductor.list_mode_options(mode), "batch_invariant": True}`. Run it with:

```bash
python tools/lint_torch_compile.py
```

## Python annotation coverage

Every pull request, including documentation-only changes, runs the **Python type
coverage** workflow. Open its **Python annotation coverage** job summary for
package-wide and per-area coverage, plus changes from the PR's merge-base.
The same report is printed in the **Report annotation coverage** step's log.
The `type-coverage` artifact contains the summary and JSON with per-function
annotations and exclusion reasons.

Raw coverage counts signatures with all parameters and the return annotated.
Strict coverage also excludes `Any`, `object`, nullable unions (`T | None` and
`Optional[T]`), `None` parameter defaults, bare generics, `Callable[..., T]`,
casts, type-checker suppressions, and `no_type_check`. A return of `-> None`
counts as typed. These conservative exclusions can include valid contracts;
the metric measures annotation syntax, not type soundness. Signature and local
variable annotations, module-local aliases, and quoted annotations are inspected;
cross-module aliases and inferred types are not resolved.

The report includes tracked Python source under `nemo_automodel/`, including
nested functions, kernels, and vendored code. It excludes tests and examples.
It reports coverage without enforcing a minimum. Run it locally with Python
3.11 or newer; no package dependencies are needed:

```bash
python tools/type_coverage.py --head HEAD --base origin/main --output-dir /tmp/type-coverage
```

Both revisions use the same reporter. Only committed source is measured;
working-tree changes are excluded.

## Unit-test runtime

Unit-test time limits are enforced at **three times the configured value** to
allow for CI load. The configured default runtime budget is 30 seconds, so new
and modified tests have an effective 90-second budget, including setup, the test
body, and teardown. A configured 15-second marker allows 45 seconds. If every
phase passes but the test exceeds its effective budget, pytest runs it once more
in the same worker with fresh function-scoped
fixtures. Shared fixtures and compiler caches can remain warm. Both attempts
must exceed the budget to fail the runtime gate; assertion failures, fixture
errors, and hard timeouts are never retried. A warning records every confirmation.

Keep model shapes small and avoid downloads or unnecessary compilation. Tests
that consistently need more than the effective budget should be optimized or moved to
functional tests. An exact `@pytest.mark.runtime_budget(...)` may tighten the
limit, but cannot raise it for a new or modified test. A changed test with a
marker above 30 seconds stops collection with a usage error; update its marker
and optimize the test, or move it to functional coverage. Existing larger allowances
retain their hard watchdog on unrelated changes; they do not impose a runtime
gate on those changes. The configured default hard watchdog is 70 seconds,
enforced at 210 seconds. The same multiplier applies once to resolved pytest
timeout markers and CLI, environment, or ini timeout settings, preserving their
usual precedence, timeout method, and function-only scope. A zero timeout stays
disabled. Global pytest timeout options still bypass the soft runtime policy.
Diagnostics show both configured and effective soft budgets. These rules apply
only under `tests/unit_tests`; workflow and subprocess timeouts are unchanged.

Changed tests are identified relative to the PR merge base (or `origin/main`
locally). Set `AUTOMODEL_RUNTIME_BUDGET_BASE=<commit>` to explicitly select a base
when reproducing a CI result. CPU and GPU unit-test jobs both limit host math
libraries to one thread per process to avoid oversubscription by spawned ranks.

## GPU unit-test shards

`L0_Unit_Tests_CPU` runs every unit test. The GPU shards skip tests marked
`cpu_only` and split the remaining tests by whole file, balanced by the per-file
seconds in `tests/unit_tests/gpu_shard_durations.json`.

Mark a module with `pytestmark = pytest.mark.cpu_only`, or a single test with
`@pytest.mark.cpu_only`, when it never uses CUDA, for example Gloo ranks on CPU
tensors. Tests under `tests/unit_tests/ci_tests/` and `tests/unit_tests/tools/`
are marked automatically. The marker only affects the GPU shards; local runs
still collect these tests.

A test file without a recorded duration counts as the median file. When the
shards drift apart, rebuild the durations from the GPU shard logs of a green run:

```bash
gh run view <run-id> --repo NVIDIA-NeMo/Automodel --log --job <shard-1-job-id> > shard1.log
gh run view <run-id> --repo NVIDIA-NeMo/Automodel --log --job <shard-2-job-id> > shard2.log
python tools/update_gpu_shard_durations.py shard1.log shard2.log --source "run <run-id>"
```

## Pre-commit

We recommand to use [prek](https://github.com/j178/prek) to ensure code quality. It is a faster and more modern alternative to [pre-commit](https://github.com/pre-commit/pre-commit).

Installation:

```bash
uv tool install prek
```

Usage:

```bash
# Install git hooks
prek install

# Run manually on all files
prek run --all-files
```

After installing the git hooks, `git commit` will automatically run incremental checks.

## Recipe checks

Before pushing example recipe or recipe CI changes, run:

```bash
git fetch origin main
uv run --script tools/recipes/check_recipes.py
```

This is the same entry point used by recipe CI. It checks example YAMLs,
nightly recipe references, every CI folder/scope combination, and required
`ci:` metadata on added recipes. It installs only PyYAML and ruamel.yaml in an
isolated Python 3.12 environment; no training stack or GPUs are needed.

By default, added recipes are detected against the merge base of `origin/main`
and `HEAD`, including staged, unstaged, and untracked additions. Use
`--base-ref <ref>` for a different base. For a committed PR range, pass
`--base-ref <base-sha> --head-ref <head-sha>`; this excludes uncommitted additions
from the new-recipe metadata check. Both refs and their history must be available
locally. Every validator reads files from the current checkout.

## Adding Documentation

Before pushing documentation changes, run the same check used by CI from the
repository root:

```bash
uv run --script tools/docs/check_docs.py
```

`tools/docs/check_docs.py` is the only docs-check entry point for contributors,
agents, and CI. Add validation steps to that tool to keep local checks and CI
in sync. The existing `make -C docs/fern docs-check` and `docs-mdx-check`
targets forward to it.

Install `uv`, Node.js 20 (including `npm`/`npx`), Git, and `make` first. The
script creates an isolated Python 3.12 environment with only the docs test
dependencies and uses the Fern CLI version pinned in `docs/fern/fern.config.json`.
Use a full Git checkout with `origin/main` available; the check fetches archived
documentation from `docs-archive` through `origin`.

The command validates documentation sources, generates model-coverage
tables, restores archived pages, and validates MDX and Fern configuration.
Generated tables and styles are cleaned up after validation, including on
failure. A nonzero exit status identifies a failed check.

Publishing uses `uv run --script tools/docs/check_docs.py --keep-generated` to retain
validated model-coverage tables for deployment. Failures still clean them up.

Validation rules and generation scripts live in `tools/docs/` (see its
[layout guide](tools/docs/README.md)). Pytest tests under
`tests/unit_tests/tools/docs/` mirror the `checks/`, `build/`, and `assets/`
modules. They run separately in CI to test the tools and their failure cases.
The checker itself needs only PyYAML; Pillow is used by the asset tool and
its regression tests.

Keep previously shared model-card source paths stable, even if the file is in
the wrong directory. The explicit MDX `slug` determines its public category,
provider, and checkpoint route. Put its sidebar entry under the correct section
in `docs/fern/versions/nightly.yml`, with `path` pointing to the original file.
Update its title, description, checkpoint links, and provider-index link to match;
add redirects in `docs/fern/docs.yml` when changing a published docs-site URL.
Existing files sharing a slug are compatibility copies: navigation must select
exactly one canonical source, and all copies must stay byte-identical. No
per-file alias registration in `tools/docs/catalog.py` is needed.

If your contribution involves documentation changes, please refer to the [Fern docs maintenance guide](.agents/contributor-skills/fern-docs/SKILL.md) guide for detailed instructions on building and serving the documentation.

## Signing Your Work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO:

  ```
  Developer Certificate of Origin
  Version 1.1

  Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

  Everyone is permitted to copy and distribute verbatim copies of this
  license document, but changing it is not allowed.


  Developer's Certificate of Origin 1.1

  By making a contribution to this project, I certify that:

  (a) The contribution was created in whole or in part by me and I
      have the right to submit it under the open source license
      indicated in the file; or

  (b) The contribution is based upon previous work that, to the best
      of my knowledge, is covered under an appropriate open source
      license and I have the right under that license to submit that
      work with modifications, whether created in whole or in part
      by me, under the same open source license (unless I am
      permitted to submit under a different license), as indicated
      in the file; or

  (c) The contribution was provided directly to me by some other
      person who certified (a), (b) or (c) and I have not modified
      it.

  (d) I understand and agree that this project and the contribution
      are public and that a record of the contribution (including all
      personal information I submit with it, including my sign-off) is
      maintained indefinitely and may be redistributed consistent with
      this project or the open source license(s) involved.
  ```

## Maintainer Edits to Your Pull Request

Maintainers may push small commits to your PR to get it merged faster, such as
formatting, merge-conflict fixes, lock file updates, or small fixes from review.
We add commits on top of yours instead of rewriting your branch, and leave a
comment saying what changed. Pull before you push again.

If you open the PR from a fork, keep "Allow edits by maintainers" checked. If
you'd rather we didn't push to your branch, say so in the PR description.
