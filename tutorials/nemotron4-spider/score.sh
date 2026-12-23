#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run with the pinned scorer and database archive from the Nemotron 4 tutorial.
# Requires Bubblewrap, util-linux, GNU coreutils and unprivileged user namespaces.
# gold.tsv contains SQL, a tab, and the database ID. Supply one prediction per
# gold row in the same order. Represent a missing prediction as __invalid_prediction__.
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 SCORE_DIR GOLD_TSV PREDICTIONS_SQL" >&2
    exit 2
fi

score_dir=$(realpath -e "$1")
gold=$(realpath -e "$2")
pred=$(realpath -e "$3")
guard=$(realpath -e "$(dirname "$0")/guarded_evaluation.py")

# Upstream treats blank lines as session boundaries and zips predictions and gold.
awk 'NF == 0 || index($0, "\r") || split($0, fields, "\t") != 2 { exit 1 } END { if (!NR) exit 1 }' "$gold"
awk 'NF == 0 || index($0, "\t") || index($0, "\r") { exit 1 } END { if (!NR) exit 1 }' "$pred"
if [[ $(awk 'END {print NR}' "$pred") != "$(awk 'END {print NR}' "$gold")" ]]; then
    echo "Prediction and gold row counts differ." >&2
    exit 1
fi

exec timeout -k 10s 4h prlimit --as=4294967296 --fsize=16777216 -- \
    bwrap --unshare-all --die-with-parent --new-session --clearenv \
    --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind-try /lib64 /lib64 \
    --proc /proc --dev /dev --tmpfs /tmp --chdir /tmp \
    --ro-bind "$guard" /guard.py --ro-bind "$score_dir/evaluator" /evaluator \
    --ro-bind "$score_dir/database" /database --ro-bind "$score_dir/nltk_data" /nltk_data \
    --ro-bind "$score_dir/env" /env --ro-bind "$gold" /gold --ro-bind "$pred" /pred \
    --setenv NLTK_DATA /nltk_data --setenv PYTHONDONTWRITEBYTECODE 1 --setenv LC_ALL C.UTF-8 \
    /env/bin/python /guard.py --gold /gold --pred /pred --db /database --etype exec --keep_distinct
