#!/bin/bash
set -euo pipefail
umask 077
source dsw/pi/paths.sh
S=state/librarian
if [[ ! -f $S/inputs/order.json ]]; then
 "$G" -m skill_rsi.benchmarks.librarian.browsecomp --train "$B/train" --heldout "$B/heldout50" --settings "$C/fixed-models.json" --output $S/inputs --seed 42
fi
for split in train eval; do
 f=benchmark
 if [ "$split" = eval ]; then f=heldout; fi
 if [[ ! -f $S/$split-suite/suite.json ]]; then
 "$G" -m skill_rsi rollout freeze --config "$C/$f.json" --output "$S/$split-suite"
 fi
done
for recipe in pi-smoke pi-30; do
 if [[ ! -f $S/$recipe/validation.jsonl ]]; then
 python -m dreaming_agent_train.cli prepare-suites --config "$C/$recipe.yaml" --train-suite $S/train-suite/suite.json --eval-suite $S/eval-suite/suite.json
 fi
done
python dsw/preflight.py --config "$C/pi-smoke.yaml"
python -m dreaming_agent_train.cli train --config "$C/pi-smoke.yaml" --dry-run
python dsw/pi/check_filter.py
echo PASS
