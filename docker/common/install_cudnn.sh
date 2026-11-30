#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

# Replace the base image's system cuDNN 9 with the libraries and headers of an nvidia-cudnn-cu13 wheel.
#
# The NGC PyTorch image installs cuDNN from Debian packages (libcudnn9-cuda-13, -dev-cuda-13, -headers-cuda-13)
# into /usr/lib/<multiarch> and /usr/include/<multiarch>. Its PyTorch links that copy, and Transformer Engine
# loads it through the libcudnn.so dev link. The files are replaced in place, behind the same sonames and links,
# so the image keeps a single cuDNN: a process maps one libcudnn.so.9, and with two copies on disk the first
# library to load would decide which version every other consumer gets.
#
# Usage: install_cudnn.sh <wheel version> <x86_64 wheel sha256> <aarch64 wheel sha256>

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <wheel version> <x86_64 wheel sha256> <aarch64 wheel sha256>" >&2
    exit 2
fi
wheel_version=$1
case "$(uname -m)" in
    x86_64) wheel_arch=x86_64; wheel_sha256=$2 ;;
    aarch64) wheel_arch=aarch64; wheel_sha256=$3 ;;
    *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

multiarch=$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null)
lib_dir=/usr/lib/${multiarch}
include_dir=/usr/include/${multiarch}
if [ ! -e "${lib_dir}/libcudnn.so.9" ]; then
    echo "No system cuDNN 9 in ${lib_dir} to replace" >&2
    exit 1
fi

work_dir=$(mktemp -d)
wheel="nvidia_cudnn_cu13-${wheel_version}-py3-none-manylinux_2_27_${wheel_arch}.whl"
curl -fsSL --retry 3 -o "${work_dir}/${wheel}" "https://pypi.nvidia.com/nvidia-cudnn-cu13/${wheel}"
echo "${wheel_sha256}  ${work_dir}/${wheel}" | sha256sum -c -
python3 -m zipfile -e "${work_dir}/${wheel}" "${work_dir}/wheel"
cudnn_dir=${work_dir}/wheel/nvidia/cudnn

version_macro() {
    awk -v name="CUDNN_$1" '$1 == "#define" && $2 == name { print $3 }' "${cudnn_dir}/include/cudnn_version.h"
}
cudnn_version="$(version_macro MAJOR).$(version_macro MINOR).$(version_macro PATCHLEVEL)"
case "${wheel_version}" in
    "${cudnn_version}".*) ;;
    *) echo "Wheel ${wheel_version} ships cuDNN headers for ${cudnn_version}" >&2; exit 1 ;;
esac

# Drop every library of the old version (versioned files, soname links and dev links), then install the
# wheel's set with the Debian layout: lib.so.<version>, lib.so.9 -> lib.so.<version>, lib.so -> lib.so.9.
rm -f "${lib_dir}"/libcudnn*.so "${lib_dir}"/libcudnn*.so.9 "${lib_dir}"/libcudnn*.so.9.*
for library in "${cudnn_dir}"/lib/libcudnn*.so.9; do
    name=$(basename "${library}" .so.9)
    install -m 0644 "${library}" "${lib_dir}/${name}.so.${cudnn_version}"
    ln -s "${name}.so.${cudnn_version}" "${lib_dir}/${name}.so.9"
    ln -s "${name}.so.9" "${lib_dir}/${name}.so"
done

# The Debian headers are <name>_v9.h files behind <name>.h links in /usr/include/<multiarch> and /usr/include.
for header in "${cudnn_dir}"/include/cudnn*_v9.h; do
    name=$(basename "${header}")
    install -m 0644 "${header}" "${include_dir}/${name}"
    for link in "${include_dir}/${name%_v9.h}.h" "/usr/include/${name}" "/usr/include/${name%_v9.h}.h"; do
        if [ ! -e "${link}" ]; then
            ln -s "${include_dir}/${name}" "${link}"
        fi
    done
done
ldconfig

# The dpkg database still lists the replaced packages; hold them so apt does not reinstall the old version.
mapfile -t cudnn_packages < <(dpkg-query -W -f='${Package} ${Status}\n' 'libcudnn9*' 2>/dev/null |
    awk '$NF == "installed" { print $1 }')
if [ "${#cudnn_packages[@]}" -gt 0 ]; then
    apt-mark hold "${cudnn_packages[@]}" >/dev/null
fi

# Compare resolved directories: with a merged /usr, ldconfig reports /lib/<multiarch> for the same files.
real_lib_dir=$(readlink -f "${lib_dir}")
for path in $(ldconfig -p | awk '/libcudnn/ { print $NF }'); do
    if [ "$(readlink -f "$(dirname "${path}")")" != "${real_lib_dir}" ]; then
        echo "cuDNN library outside ${lib_dir} on the loader path: ${path}" >&2
        exit 1
    fi
done
for link in "${lib_dir}"/libcudnn*.so.9; do
    expected="${lib_dir}/$(basename "${link}" .so.9).so.${cudnn_version}"
    if [ "$(readlink -f "${link}")" != "${expected}" ]; then
        echo "${link} does not resolve to ${expected}" >&2
        exit 1
    fi
done
rm -rf "${work_dir}"
echo "Installed cuDNN ${wheel_version} in ${lib_dir}"
