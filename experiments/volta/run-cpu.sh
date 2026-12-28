#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
grep -m1 'model name' /proc/cpuinfo || true
g++ --version | head -1
g++ -O3 -std=c++17 -Wall -Wextra lut.cpp -o "$bin"
"$bin"
python phases.py
