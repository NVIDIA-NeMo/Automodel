# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

ARG CUDA_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.11-cuda13.5-devel-ubuntu24.04
ARG PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
ARG BASE_IMAGE=cuda

FROM ${CUDA_IMAGE} AS cuda
# Install dependencies
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12-dev \
    python3 \
    python3-dev \
    python3-venv \
    python-is-python3 \
    curl \
    git \
    libopenmpi-dev && \
    rm -rf /var/lib/apt/lists/*

# The CUDA base uses public PyTorch wheels, which may lack NCCL-EP build headers.
ARG TE_WITH_NCCL_EP=0

FROM ${PYTORCH_IMAGE} AS pytorch
# Use cuDNN 9.29.0.40 instead of the base image's 9.28.0.42 by upgrading the Debian packages the base image installs
# it with, from NVIDIA's CUDA repository. Remove this layer once the base image ships cuDNN 9.29 or later.
ENV CUDNN_VERSION=9.29.0.40
RUN CUDA_REPO="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$(. /etc/lsb-release; echo "${DISTRIB_RELEASE}" | tr -d .)/$(uname -m | sed s/aarch64/sbsa/)" && \
    curl -fsSL "${CUDA_REPO}/3bf863cc.pub" -o /usr/share/keyrings/nvidia-cuda.asc && \
    echo "deb [signed-by=/usr/share/keyrings/nvidia-cuda.asc] ${CUDA_REPO}/ /" > /etc/apt/sources.list.d/nvidia-cuda.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends "libcudnn9-cuda-13=${CUDNN_VERSION}-1" \
        "libcudnn9-dev-cuda-13=${CUDNN_VERSION}-1" "libcudnn9-headers-cuda-13=${CUDNN_VERSION}-1" && \
    rm -f /etc/apt/sources.list.d/nvidia-cuda.list /usr/share/keyrings/nvidia-cuda.asc && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# The NGC PyTorch base provides NCCL and the symmetric-memory headers for NCCL-EP.
ARG TE_WITH_NCCL_EP=1

FROM ${BASE_IMAGE} AS update_base_container

ENV PIP_NO_CACHE_DIR=1
WORKDIR /opt

ENV DEBIAN_FRONTEND=noninteractive
# Address CVE-2025-68973
RUN apt-get update && apt-get install -y --only-upgrade gnupg && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Replace bundled Nsight Systems binaries built with a vulnerable Go toolchain.
# Match the pinned devtools release used by NVIDIA-NeMo/RL#4343.
# Remove entire EFA metrics plugins bundled with a vulnerable Go toolchain after installation.
RUN rm -rf /usr/local/cuda*/NsightSystems-cli-* /opt/nvidia/nsight-systems* && \
    (apt-get remove --purge -y --allow-change-held-packages 'nsight-systems*' || true) && \
    NSYS_VERSION="2026.5.1.161-265138896106v0" && \
    NSYS_RELEASE=$(echo "${NSYS_VERSION}" | cut -d. -f1-3) && \
    NSYS_REPO="https://developer.download.nvidia.com/devtools/repos/ubuntu$(. /etc/lsb-release; echo "${DISTRIB_RELEASE}" | tr -d .)/$(dpkg --print-architecture)" && \
    curl -fsSL "${NSYS_REPO}/nvidia.pub" -o /usr/share/keyrings/nvidia-devtools.asc && \
    echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools.asc] ${NSYS_REPO}/ /" \
        > /etc/apt/sources.list.d/nvidia-devtools.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends "nsight-systems-cli-${NSYS_RELEASE}=${NSYS_VERSION}" && \
    rm -rf "/opt/nvidia/nsight-systems-cli/${NSYS_RELEASE}/target-linux-x64/plugins/efa_metrics" \
        "/opt/nvidia/nsight-systems-cli/${NSYS_RELEASE}/target-linux-sbsa-armv8/plugins/efa_metrics" && \
    rm -f /etc/apt/sources.list.d/nvidia-devtools.list /usr/share/keyrings/nvidia-devtools.asc && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Pin uv and uvx with patched quinn-proto (GHSA-4w2j-m93h-cj5j) on the system path.
# Remove the base image's root-local copies so stale vulnerable binaries are not shipped.
ENV UV_VERSION="0.11.26"
ARG TARGETARCH
RUN case "${TARGETARCH}" in \
        amd64) \
            uv_arch="x86_64"; \
            uv_sha256="6426a73c3837e6e2483ee344cbc00f36394d179afcba6183cb77437e67db4af0"; \
            ;; \
        arm64) \
            uv_arch="aarch64"; \
            uv_sha256="befa1a59c91e96eb601b0fd9a97c03dd666f17baba644b2b4db9c59a767e387e"; \
            ;; \
        *) \
            echo "Unsupported TARGETARCH for uv: ${TARGETARCH}" >&2; \
            exit 1; \
            ;; \
    esac && \
    uv_archive="uv-${uv_arch}-unknown-linux-gnu.tar.gz" && \
    curl -fLSs -o "/tmp/${uv_archive}" \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${uv_archive}" && \
    echo "${uv_sha256}  /tmp/${uv_archive}" | sha256sum -c - && \
    tar -xzf "/tmp/${uv_archive}" -C /tmp && \
    install -m 0755 "/tmp/uv-${uv_arch}-unknown-linux-gnu/uv" /usr/local/bin/uv && \
    install -m 0755 "/tmp/uv-${uv_arch}-unknown-linux-gnu/uvx" /usr/local/bin/uvx && \
    rm -rf "/tmp/${uv_archive}" "/tmp/uv-${uv_arch}-unknown-linux-gnu" && \
    rm -f /root/.local/bin/uv /root/.local/bin/uvx
ENV PATH="/usr/local/bin:$PATH"
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV UV_CACHE_DIR=/opt/uv_cache
ENV PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
ARG RUNTIME_UID=65532
ARG RUNTIME_GID=65532
RUN if ! getent group "${RUNTIME_GID}" >/dev/null; then \
        groupadd --gid "${RUNTIME_GID}" nemo-runtime; \
    fi && \
    if ! getent passwd "${RUNTIME_UID}" >/dev/null; then \
        useradd --no-log-init --uid "${RUNTIME_UID}" --gid "${RUNTIME_GID}" \
            --create-home --home-dir /home/nemo-runtime --shell /bin/bash nemo-runtime; \
    fi && \
    install -d -o "${RUNTIME_UID}" -g "${RUNTIME_GID}" \
        /home/nemo-runtime \
        /opt/Automodel \
        /opt/uv_cache \
        /opt/uv_cache/xdg && \
    uv venv ${UV_PROJECT_ENVIRONMENT} --system-site-packages && \
    chown -R "${RUNTIME_UID}:${RUNTIME_GID}" ${UV_PROJECT_ENVIRONMENT}

# Torchrun uses uv venv
RUN if [ -f /usr/local/bin/torchrun ]; then \
        sed -i '1c\#!/opt/venv/bin/python3' /usr/local/bin/torchrun; \
    fi

FROM update_base_container AS automodel_dep

# Install TE
ARG INSTALL_TE=True
ARG TE_COMMIT=v2.21.0
# TE 2.19+ expands the 100 family target to 107a when CUDA 13.4+ is used.
ARG TE_CUDA_ARCHS="80;90;100;120"
ARG TE_BUILD_MAX_JOBS=8
ARG TE_BUILD_THREADS_PER_JOB=8
# INSTALL_TE=False may reuse TE from the base image only when its PyTorch
# binding is already compatible. Otherwise rebuild it against the exact
# PyTorch/CUDA stack in this image to avoid carrying a stale native extension.
RUN if [ "$INSTALL_TE" = "True" ] || [ "$TE_WITH_NCCL_EP" = "1" ] || \
        ! python -c "from importlib.metadata import version; from packaging.version import Version; assert Version(version('transformer-engine')) >= Version('2.21.0'); import transformer_engine.pytorch"; then \
    pip uninstall -y transformer-engine transformer-engine-cu12 transformer-engine-cu13 transformer-engine-torch && \
    git clone https://github.com/NVIDIA/TransformerEngine.git && \
    cd TransformerEngine && \
    git fetch origin "$TE_COMMIT" && \
    git checkout FETCH_HEAD && \
    git submodule update --init --recursive && \
    pip install nvidia-mathdx==25.1.1 && \
    env \
        NVTE_FRAMEWORK=pytorch \
        NVTE_RELEASE_BUILD=0 \
        NVTE_BUILD_METAPACKAGE=0 \
        NVTE_CUDA_ARCHS="$TE_CUDA_ARCHS" \
        NVTE_WITH_NCCL_EP="$TE_WITH_NCCL_EP" \
        NVTE_BUILD_MAX_JOBS="$TE_BUILD_MAX_JOBS" \
        NVTE_BUILD_THREADS_PER_JOB="$TE_BUILD_THREADS_PER_JOB" \
        NVTE_NO_LOCAL_VERSION=1 \
        pip install --no-cache-dir --no-build-isolation -v . && \
    cd ../ && rm -rf TransformerEngine; \
    fi

# Install HybridEP / DeepEP: nvshmem wheel 3.6.5.
# The pinned hybrid-ep revision includes DeepEP #699, which inherits PyTorch's C++ standard
# instead of forcing C++17 (PyTorch's Rubin builds require C++20).
# deepep.patch also backports https://github.com/deepseek-ai/DeepEP/pull/564 for NVSHMEM 3.6.5 compatibility.
# Remove the configs.cuh/ibgda_device.cuh hunks when the pinned revision includes that fix.
# The pinned revision includes https://github.com/deepseek-ai/DeepEP/pull/750,
# which falls back to DMA-BUF when legacy ibv_reg_mr registration fails.
COPY docker/common/deepep.patch /opt/deepep.patch
ARG DEEPEP_COMMIT=96e3d1fc77be942438673e88b07be21d454af8a9
ENV HYBRID_EP_MULTINODE=1
ENV RDMA_CORE_HOME=/opt/rdma-core/build
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/:$LD_LIBRARY_PATH
RUN apt-get update && apt-get install -y --allow-change-held-packages \
        rdma-core libibverbs-dev && \
    apt-get clean && \
    ARCH_LIB=$(dpkg-architecture -qDEB_HOST_MULTIARCH) && \
    test -f /usr/lib/${ARCH_LIB}/libmlx5.so || \
        ln -sf /usr/lib/${ARCH_LIB}/libmlx5.so.1 /usr/lib/${ARCH_LIB}/libmlx5.so && \
    mkdir -p ${RDMA_CORE_HOME} && \
    ln -sfn /usr/include ${RDMA_CORE_HOME}/include && \
    ln -sfn /usr/lib/${ARCH_LIB} ${RDMA_CORE_HOME}/lib && \
    git clone https://github.com/deepseek-ai/DeepEP.git && \
    cd DeepEP && \
    git fetch origin $DEEPEP_COMMIT && \
    git checkout FETCH_HEAD && \
    patch -p1 < /opt/deepep.patch && \
    pip install --no-cache-dir nvidia-nvshmem-cu13==3.6.5 && \
    NVSHMEM_LIB_PATH=$(pip show nvidia-nvshmem-cu13 | grep "Location:" | cut -d' ' -f2)/nvidia/nvshmem/lib && \
    ln -sf ${NVSHMEM_LIB_PATH}/libnvshmem_host.so.3 ${NVSHMEM_LIB_PATH}/libnvshmem_host.so && \
    apt-get update && apt-get install -y --no-install-recommends libnvidia-ml-dev && \
    CPLUS_INCLUDE_PATH=/usr/local/cuda/include/cccl \
        TORCH_CUDA_ARCH_LIST="9.0 10.0 12.0" \
        pip install --no-cache-dir --no-build-isolation -v . && \
    apt-get purge -y libnvidia-ml-dev && apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /opt/deepep.patch && \
    cd / && rm -rf DeepEP

# Install Bitsandbytes
ARG INSTALL_BITSANDBYTES=True
ARG BITSANDBYTES_COMMIT=0.49.2
# Unset by default so cmake/make run exactly as before (serial make, no nvcc --threads);
# upstream CI passes values to run make -j and compile the 8 CUDA targets in parallel.
ARG BNB_BUILD_MAX_JOBS
ARG BNB_BUILD_THREADS_PER_JOB
# Include native Blackwell targets, especially SM121 for DGX Spark, instead of relying on forward-compatible PTX.
RUN if [ $INSTALL_BITSANDBYTES = "True" ]; then \
    git clone https://github.com/bitsandbytes-foundation/bitsandbytes.git && \
    cd bitsandbytes && \
    git pull && \
    git fetch origin $BITSANDBYTES_COMMIT && \
    git checkout FETCH_HEAD && \
    cmake -DCOMPUTE_BACKEND=cuda -DCOMPUTE_CAPABILITY="80;86;90;100;110;120;121" \
        ${BNB_BUILD_THREADS_PER_JOB:+"-DCMAKE_CUDA_FLAGS=--threads ${BNB_BUILD_THREADS_PER_JOB}"} \
        -S . && \
    make ${BNB_BUILD_MAX_JOBS:+"-j${BNB_BUILD_MAX_JOBS}"} && \
    cmake -DCOMPUTE_BACKEND=cpu -S . && \
    make ${BNB_BUILD_MAX_JOBS:+"-j${BNB_BUILD_MAX_JOBS}"} && \
    pip install . && \
    cd ../ && rm -rf bitsandbytes; \
    fi

# Install UCCL-EP (Azure-compatible RDMA for expert parallelism)
COPY scripts/setup_uccl_ep.sh /opt/setup_uccl_ep.sh
ARG INSTALL_UCCL_EP=False
RUN if [ "$INSTALL_UCCL_EP" = "True" ]; then \
    apt-get update -qq && \
    apt-get install -y --no-install-recommends libibverbs-dev librdmacm-dev && \
    rm -rf /var/lib/apt/lists/* && \
    bash /opt/setup_uccl_ep.sh --no-efa --skip-apt && \
    rm -f /opt/setup_uccl_ep.sh; \
    fi

# ---- Wheel builder: compile the heavy AOT source packages off the uv-sync path (cached across uv.lock bumps).
# Build torchao, FlashMLA, then FA3/FA4 sequentially and cap compiler parallelism to stay within CI memory limits.
FROM automodel_dep AS wheel_builder

# torchao MXFP8: build w/ submodules (PyPI wheels omit mxfp8 CUDA kernels on aarch64); pin v0.17.0 (v0.14.1 ~2.5x slower; main needs nvidia-cutlass-dsl).
# v0.17.0 names a non-argument in one triton.autotune key, which Triton 3.9 (26.11 base) rejects when
# torchao.prototype.moe_training is imported; see docker/common/torchao-autotune-key.patch.
ARG TORCHAO_REF=v0.17.0
COPY docker/common/torchao-autotune-key.patch /tmp/torchao-autotune-key.patch
RUN mkdir -p /wheels && \
    git clone --depth 1 --branch ${TORCHAO_REF} --recurse-submodules --shallow-submodules \
        https://github.com/pytorch/ao.git /tmp/torchao && \
    patch_file=/tmp/torchao-autotune-key.patch && \
    if git -C /tmp/torchao apply --check "$patch_file" 2>/dev/null; then \
        git -C /tmp/torchao apply "$patch_file"; \
    else \
        git -C /tmp/torchao apply --reverse --check "$patch_file"; \
    fi && \
    TORCH_CUDA_ARCH_LIST="9.0 10.0 12.0" MAX_JOBS=8 \
        pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels /tmp/torchao && \
    rm -rf /tmp/torchao "$patch_file"

# FlashMLA sparse prefill forward used by the GLM-5.2/5.3 cuDNN DSA backend.
# This is the source revision used for the cuDNN numerical and full-model validation.
ARG FLASH_MLA_REF=b7643bd54521f563b839b98289b5cd048c062ba2
RUN git clone --filter=blob:none --no-checkout \
        https://github.com/deepseek-ai/FlashMLA.git /tmp/FlashMLA && \
    git -C /tmp/FlashMLA checkout "${FLASH_MLA_REF}" && \
    git -C /tmp/FlashMLA submodule update --init --recursive && \
    CPLUS_INCLUDE_PATH=/usr/local/cuda/include/cccl MAX_JOBS=8 NVCC_THREADS=2 \
        pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels /tmp/FlashMLA && \
    rm -rf /tmp/FlashMLA

# FA3 (Hopper-only, SM90a-locked, ~25 min nvcc) + FA4 cute (Blackwell, lightweight). arm64 -> skip FA3: GB200 target, QEMU cross-build impractical.
# Pin >= #2762/#2507: older refs rebuilt the CuTe compile key every call when max_seqlen
# is a tensor (varlen/packed), so HF models recompiled each step. Also picks up #2745
# (fwd dynamic-shape correctness) and #2819 (faster SM100 mask compile).
# Includes #2888: native head_dim=192 SM90 GQA backward postprocessing.
# Includes #2962/#2968: head_dim=256 runs on the general SM100 kernels, which accept mask_mod and
# block sparsity (Qwen3.8-Flash-Next FA4 QSA), and #3029: the sm_107 (VR200) SMEM descriptor fix.
ARG FLASH_ATTN_REF=b038b4974f26ba3bc8ab3c8b840c60b0432ce39b
ARG INSTALL_FA3=true
ARG INSTALL_FA4=true
ARG TARGETARCH
# MAX_JOBS (ninja jobs) for the FA3 build; the default keeps today's behavior, upstream CI passes
# a higher value. NVCC_THREADS cannot help: each FA3 file compiles for one gencode target (sm_90a).
ARG FA3_MAX_JOBS=16
RUN if [ "$TARGETARCH" = "arm64" ]; then INSTALL_FA3=false; fi && \
    if [ "$INSTALL_FA3" = "true" ] || [ "$INSTALL_FA4" = "true" ]; then \
        git clone --filter=blob:none https://github.com/Dao-AILab/flash-attention.git /tmp/fa && \
        cd /tmp/fa && git checkout ${FLASH_ATTN_REF} && \
        git submodule update --init csrc/cutlass; \
    fi && \
    if [ "$INSTALL_FA3" = "true" ]; then \
        cd /tmp/fa/hopper && \
        FLASH_ATTENTION_DISABLE_SM80=TRUE MAX_JOBS=${FA3_MAX_JOBS} NVCC_THREADS=2 \
        pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels . ; \
    fi && \
    if [ "$INSTALL_FA4" = "true" ]; then \
        pip wheel --no-cache-dir --no-deps -w /wheels /tmp/fa/flash_attn/cute ; \
    fi && \
    rm -rf /tmp/fa

FROM automodel_dep AS automodel_dependencies

WORKDIR /opt/Automodel

# torchao MXFP8 + FlashMLA + FA3/FA4: prebuilt wheels from the wheel_builder stage, installed into system site-packages
# before uv sync — pip targets system deps, uv the venv (torchao/FA gated `never`, FlashMLA absent from the lock),
# so uv sync won't prune or shadow them.
# The wheelhouse is bind-mounted for the duration of this RUN rather than COPYed in. A
# COPY commits /tmp/wheels to its own layer, and the `rm -rf /tmp/wheels` that used to be
# at the end of this RUN could only write a whiteout on top of it -- a layer that is
# already committed cannot be removed by a later one. Both layers shipped, so the prebuilt
# wheels were in the image twice: once installed into site-packages, and once as the
# deleted-but-still-present copy under /tmp/wheels.
#
# A bind mount is never committed, so there is nothing left to remove -- and `rm` could not
# remove it anyway, since the mount is read-only and still busy while the RUN is executing.
# That is why the `rm -rf /tmp/wheels` that used to end this RUN is gone.
ARG INSTALL_FA4=true
RUN --mount=type=bind,from=wheel_builder,source=/wheels,target=/tmp/wheels \
    pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && \
    if [ "$INSTALL_FA4" = "true" ]; then \
        pip install --no-cache-dir "nvidia-cutlass-dsl[cu13]==4.8.0" && \
        FA2_DIR=$(python -c "import flash_attn, os; print(os.path.dirname(flash_attn.__file__))") && \
        VENV_CUTE=/opt/venv/lib/python3.12/site-packages/flash_attn/cute && \
        { [ -e "$FA2_DIR/cute" ] || ln -s "$VENV_CUTE" "$FA2_DIR/cute"; }; \
    fi

# Address base image CVE
RUN pip install "aiohttp>=3.14.3" \
        "black>=26.3.1" \
        "GitPython>=3.1.59" \
        "jaraco-context>=6.1.0" \
        "jupyter-server>=2.21.1" \
        "jupyterlab>=4.5.10" \
        "mistune>=3.3.0" \
        "nbconvert>=7.17.0" \
        "notebook>=7.5.6" \
        "onnx>=1.22.0" \
        "pillow>=13.0.0" \
        "protobuf>=6.33.5" \
        "setuptools>=83.0.0" \
        "tornado>=6.5.5" \
        "urllib3>=2.7.0" && \
    pip uninstall -y nvidia-dali-cuda130 wandb && \
    rm -rf /opt/pytorch/pytorch/third_party/onnx

ARG RUNTIME_UID=65532
ARG RUNTIME_GID=65532
COPY --chown=${RUNTIME_UID}:${RUNTIME_GID} pyproject.toml uv.lock /opt/Automodel/
COPY --chown=${RUNTIME_UID}:${RUNTIME_GID} nemo_automodel/__init__.py nemo_automodel/package_info.py /opt/Automodel/nemo_automodel/
COPY --chown=${RUNTIME_UID}:${RUNTIME_GID} docker/common/uv-pytorch.toml docker/common/uv-pytorch.lock /opt/Automodel/docker/common/
COPY --chown=${RUNTIME_UID}:${RUNTIME_GID} docker/common/update_pyproject_pytorch.sh /opt/Automodel/docker/common/

# Install Automodel
ARG BASE_IMAGE=cuda
ARG AUTOMODEL_INSTALL=all
# Include both Blackwell targets supported by the pinned MoK source.
ARG MOK_ARCH=ALL
# `msa` is SM100-only so it stays out of `all`, but the image needs it: the MiniMax M3 MSA
# recipe under examples/vlm_finetune/ runs in release CI (`ci.nemo_ci_schedule: release`).
ARG UV_SYNC_ARGS="--locked"
# MAX_JOBS for source builds inside uv sync (MagiAttention dominates); the default keeps today's
# behavior, upstream CI passes a higher value.
ARG UV_SYNC_MAX_JOBS=8
# Preserve locally built wheels for source-only CUDA packages such as flash-attn,
# causal-conv1d and mamba-ssm across BuildKit builds. Separate GPU targets so
# switching MOK_ARCH cannot reuse a wheel compiled for the other architecture.
# Ray's runtime-env agent prepends thirdparty_files to sys.path, bypassing our
# aiohttp CVE constraint. Remove the entire vendored HTTP dependency bundle so
# the agent uses the coherent, patched dependency set installed by uv sync.
# ray/jars/ray_dist.jar vendors a flagged jackson (GHSA-r7wm-3cxj-wff9) that upstream
# has not bumped; Automodel uses Ray from Python only, so drop the Java worker jars.
RUN --mount=type=cache,target=/opt/uv_cache,sharing=locked \
    if [ "$BASE_IMAGE" = "pytorch" ]; then \
        bash docker/common/update_pyproject_pytorch.sh /opt/Automodel; \
    fi && \
    MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY="90,100" \
        MAGI_ATTENTION_PREBUILD_FFA=0 \
        MAX_JOBS=${UV_SYNC_MAX_JOBS} \
        UV_CONCURRENT_INSTALLS=8 \
        UV_CACHE_DIR=${UV_CACHE_DIR}/${MOK_ARCH} \
        MOK_ARCH=${MOK_ARCH} \
        uv sync --extra $AUTOMODEL_INSTALL --extra msa --extra mok --extra ffpa --all-groups $UV_SYNC_ARGS && \
    python -c "import importlib.metadata as m; import magi_attention; print('magi-attention', m.version('magi-attention'))" && \
    rm -rf ${UV_PROJECT_ENVIRONMENT}/lib/python*/site-packages/ray/jars && \
    rm -rf ${UV_PROJECT_ENVIRONMENT}/lib/python*/site-packages/ray/_private/runtime_env/agent/thirdparty_files && \
    chown -R "${RUNTIME_UID}:${RUNTIME_GID}" ${UV_PROJECT_ENVIRONMENT}

# CI can supply this stage as a digest-pinned named build context, skipping all
# dependency compilation. Ordinary Docker builds still build the stage above.
FROM automodel_dependencies AS automodel_final
ARG BASE_IMAGE=cuda
# A prebuilt dependency context needs the same explicit flag used to build it.
ARG TE_WITH_NCCL_EP
ARG RUNTIME_UID=65532
ARG RUNTIME_GID=65532

# Persistent disk cache for FA4's CuTe-DSL JIT (amortizes kernel compiles across restarts)
ENV FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1

# On Google Cloud A3 Ultra, A4, A4X and A4X Max machines, the NGC PyTorch base image's shell
# init (/etc/shinit_v2) enables Google's NCCL profiler plugin (CoMMA), which by default uploads
# NCCL telemetry to Google. Turn the telemetry off and do not load the plugin. The shell init
# runs in every bash process and would set NCCL_PROFILER_PLUGIN=gcp again, so make it keep a
# value that is already set. Run with NCCL_PROFILER_PLUGIN=gcp NCCL_TELEMETRY_MODE=3 to opt in.
ENV NCCL_TELEMETRY_MODE=0 \
    NCCL_PROFILER_PLUGIN=none
RUN if [ -f /opt/gcp/nccl-plugins/lib64/libnccl-profiler-gcp.so ]; then \
        sed -i 's/^\( *\)export NCCL_PROFILER_PLUGIN=gcp$/\1export NCCL_PROFILER_PLUGIN=${NCCL_PROFILER_PLUGIN:-gcp}/' /etc/shinit_v2 && \
        grep -qF 'export NCCL_PROFILER_PLUGIN=${NCCL_PROFILER_PLUGIN:-gcp}' /etc/shinit_v2 || \
        { echo "Update the NCCL_PROFILER_PLUGIN patch for this base image's /etc/shinit_v2" >&2; exit 1; }; \
    fi

COPY --chown=${RUNTIME_UID}:${RUNTIME_GID} . /opt/Automodel

# The checkout is owned by RUNTIME_UID but the image still runs as root by default,
# so Git would reject /opt/Automodel for dubious ownership. Trust it system-wide to
# keep both identities able to read the repository history.
RUN git config --system --add safe.directory /opt/Automodel

# Re-apply PyTorch overrides after full COPY (which overwrites the modified pyproject.toml/uv.lock)
RUN if [ "$BASE_IMAGE" = "pytorch" ]; then \
        bash docker/common/update_pyproject_pytorch.sh /opt/Automodel; \
    fi

# The optional NVGEMM probe must tolerate CUTLASS operators that cannot import against
# the FA4/FFPA-compatible CuTe DSL version (PyTorch #198292, in the base since 26.11).
# This preserves torch.compile's other GEMM backends and all compiled tests.
RUN if [ "$BASE_IMAGE" = "pytorch" ]; then \
        python -c "from torch._inductor.utils import ensure_nv_universal_gemm_available; ensure_nv_universal_gemm_available()"; \
    fi

# fla-core 0.5.2 names a non-argument in one triton.autotune key, which Triton 3.9 (26.11 base)
# rejects when fla is imported; see docker/common/fla-autotune-keys.patch. find_spec locates fla
# without importing it.
RUN site_packages=$(python -c "import importlib.util, pathlib; spec = importlib.util.find_spec('fla'); print(pathlib.Path(spec.origin).parents[1] if spec else '')") && \
    if [ -n "$site_packages" ]; then \
        patch_file=/opt/Automodel/docker/common/fla-autotune-keys.patch && \
        if git -C "$site_packages" apply --check "$patch_file" 2>/dev/null; then \
            git -C "$site_packages" apply "$patch_file"; \
        else \
            git -C "$site_packages" apply --reverse --check "$patch_file"; \
        fi && \
        chown "${RUNTIME_UID}:${RUNTIME_GID}" "$site_packages/fla/ops/cp/chunk_delta_h.py"; \
    fi

# Fail the image build before publication if PyTorch headers cannot compile as
# C++20, torch._grouped_mm is unavailable, or a bundled native extension has
# unresolved PyTorch/CUDA symbols. MoK links libcuda directly; use the toolkit's
# stub only for this import check on builders without an NVIDIA driver.
# Load installed pytest entry points too: system-site-packages can expose a
# base-image plugin whose module is shadowed by an older venv dependency.
RUN mkdir -p /tmp/cuda-driver-stubs && \
    ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-driver-stubs/libcuda.so.1 && \
    LD_LIBRARY_PATH=/tmp/cuda-driver-stubs:${LD_LIBRARY_PATH} \
        MAX_JOBS=2 python docker/common/verify_native_runtime.py --base-image "$BASE_IMAGE" --nccl-ep="${TE_WITH_NCCL_EP-0}" && \
    rm -rf /tmp/cuda-driver-stubs && \
    python -c "from _pytest.config import get_config; get_config().pluginmanager.load_setuptools_entrypoints('pytest11')"

WORKDIR /opt/Automodel

COPY <<EOF /opt/venv/env.sh
export UV_PROJECT_ENVIRONMENT=/opt/venv
export PATH="/opt/venv/bin:$PATH"
export UV_LINK_MODE=copy
export PATH="/usr/local/bin:$PATH"
EOF

RUN chmod +x /opt/venv/env.sh

ARG NVIDIA_BUILD_ID
ENV NVIDIA_BUILD_ID=${NVIDIA_BUILD_ID:-<unknown>}
LABEL com.nvidia.build.id="${NVIDIA_BUILD_ID}"
ARG NVIDIA_BUILD_REF
LABEL com.nvidia.build.ref="${NVIDIA_BUILD_REF}"

ARG RC_DATE=00.00
ARG TARGETARCH
# NOTICES.txt file points to where the OSS source code is archived
RUN echo "This distribution includes open source which is archived at the following URL: https://opensource.nvidia.com/oss/teams/nvidia/nemo-automodel/${RC_DATE}:linux-${TARGETARCH}/index.html" > NOTICES.txt && \
    echo "For further inquiries or assistance, contact us at oss-requests@nvidia.com" >> NOTICES.txt

# Runtime callers select this UID and set HOME/cache variables explicitly; the
# published image remains root by default. Prove that the non-root contract
# works before restoring that default.
USER ${RUNTIME_UID}:${RUNTIME_GID}
RUN export HOME=/home/nemo-runtime \
        XDG_CACHE_HOME=/opt/uv_cache/xdg && \
    test "$(id -u)" = "${RUNTIME_UID}" && \
    test -w "${HOME}" && \
    test -w "${XDG_CACHE_HOME}" && \
    test -w "${UV_CACHE_DIR}" && \
    test -x /usr/local/bin/uv && \
    test -x /usr/local/bin/uvx && \
    test -x /opt/venv/bin/python && \
    venv_site_packages="$(python -c 'import site; print(site.getsitepackages()[0])')" && \
    touch /opt/Automodel/.nonroot-write-probe \
        /opt/venv/.nonroot-write-probe \
        /opt/uv_cache/.nonroot-write-probe \
        "${venv_site_packages}/.nonroot-write-probe" && \
    rm /opt/Automodel/.nonroot-write-probe \
        /opt/venv/.nonroot-write-probe \
        /opt/uv_cache/.nonroot-write-probe \
        "${venv_site_packages}/.nonroot-write-probe"

USER root
