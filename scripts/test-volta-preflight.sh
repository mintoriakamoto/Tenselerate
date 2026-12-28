#!/usr/bin/env bash
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin"
export CUDA_ROOT="$tmp" NCU="$tmp/bin/ncu" PROFILE_VOLTA=1
printf '%s\n' '#!/bin/sh' 'case "$1" in --version) echo "release $VER, V12" ;; --list-gpu-code) echo "$GPU" ;; *) exit 1 ;; esac' > "$tmp/bin/nvcc"
printf '%s\n' '#!/bin/sh' 'echo "Version $PROF"' > "$NCU"
chmod +x "$tmp/bin/nvcc" "$NCU"
export PROF=2025.2.1 VER=12.9 GPU=sm_70
run() { bash "$(dirname "$0")/build-volta.sh" --check; }
run
if VER=13.0 run || GPU=sm_75 run || PROF=2025.3.0 run || VER=12.90 run; then exit 1; fi
PROFILE_VOLTA=0 PROF=2025.3.0 run
echo "PASS 6 mocked preflight checks"
