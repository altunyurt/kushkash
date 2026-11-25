#!/usr/bin/env bash
# Execute every chapter in order, in place (outputs saved in the notebooks). Results: $KK_ROOT/kk_results/
set -euo pipefail
cd "$(dirname "$0")"
for nb in 0*.ipynb 1*.ipynb; do
  echo "=== $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb" || echo "!!! $nb failed, continuing"
done
