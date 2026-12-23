#!/usr/bin/env bash
set -euo pipefail
data_dir=${1:?Usage: scripts/prepare_g1.sh PATH_TO_MOTIONS}
: "${HF_TOKEN:?Set HF_TOKEN to a read token with access to BONES-SEED}"
for stage in categories human g1 finalize; do
    python tools/prepare_full_smpl.py --stage "$stage" --out "$data_dir" --robot g1
done
