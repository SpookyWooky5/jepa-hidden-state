#!/usr/bin/env bash
# Part 1: the cliff toy. ~35 min per seed on a GTX 1650 (`python -m toy.run_toy --tiny` for a 1-min smoke run).
set -eu; source "$(dirname "$0")/common.sh"
for s in 0 1 2; do $PY -m toy.run_toy --seed $s; done
$PY -m toy.aggregate runs/toy/*-seed*        # -> figures/toy_*.png, results/toy_summary.json
