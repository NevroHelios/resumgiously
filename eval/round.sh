#!/usr/bin/env bash
# usage: bash eval/round.sh <tag> [daily_match args...]  -> dry run + gold eval (union labels), prints macro + per user
set -e
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 GOLD_INCLUDE_POOL=1
tag=$1; shift
mkdir -p logs/rounds
uv run python -m ml.slices.daily_match.run --dev --dry-run "$@" > logs/rounds/$tag.log 2>&1
uv run python -m ml.slices.evaluate.run --dev --dry-run --what gold >> logs/rounds/$tag.log 2>&1
cp ml/slices/evaluate/results/eval_2026-12-07_dev_dryrun.json logs/rounds/$tag.json
grep -E "^\| (tune|held_out) \|" logs/rounds/$tag.log | sed "s/^/$tag /"
