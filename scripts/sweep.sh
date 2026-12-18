#!/usr/bin/env bash
# Settings exploration: runs each variant with each seed, a few runs at the same time.
#
# Each run gets its own directory <OUT>/<variant>_seed<seed>/ with metrics.csv.
# <OUT>/runs.csv lists all runs: run name, variant, seed, and the changed settings.
# The variants come from a variant set file (SET). The file defines VARIANTS, an associative array from
# variant name to TOML settings, and optionally RUN_SETTINGS, extra lines for the [run] section of all runs.
# A variant changes only the settings in its entry. All other settings have their defaults.
#
# Environment variables (defaults in brackets):
#   SET [scripts/variants/coevolution.sh]  OUT [runs/sweep_<date>_<time>]  SECONDS_PER_RUN [600]
#   PARALLEL [4]  THREADS [4]  SEEDS ["1 2 3"]
#
# Ctrl+C stops all running runs. Each one writes a checkpoint. Runs that did not start are skipped.

set -euo pipefail

OUT=${OUT:-runs/sweep_$(date +%Y%m%d_%H%M)}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-600}
PARALLEL=${PARALLEL:-4}
THREADS=${THREADS:-4}
SEEDS=${SEEDS:-"1 2 3"}
SET=${SET:-scripts/variants/coevolution.sh}
RUN_SETTINGS=""

# shellcheck source=/dev/null
source "$SET"

if [[ -e "$OUT/runs.csv" ]]; then
    echo "error: $OUT/runs.csv exists. Use another OUT directory." >&2
    exit 1
fi

cargo build --release --quiet
BIN=target/release/arena
mkdir -p "$OUT/configs"
echo "run,variant,seed,settings" > "$OUT/runs.csv"

start_run() {
    local variant=$1 seed=$2
    local name="${variant}_seed${seed}"
    local config="$OUT/configs/$name.toml"
    {
        echo "[run]"
        echo "name = \"$name\""
        echo "output_dir = \"$OUT\""
        echo "seed = $seed"
        echo "threads = $THREADS"
        echo "max_generations = 100000000"
        echo "max_seconds = $SECONDS_PER_RUN"
        echo "checkpoint_interval = 1000"
        echo "progress_interval_seconds = 60"
        echo "$RUN_SETTINGS"
        echo
        echo "${VARIANTS[$variant]}"
    } > "$config"
    echo "$name,$variant,$seed,\"${VARIANTS[$variant]//$'\n'/; }\"" >> "$OUT/runs.csv"
    mkdir -p "$OUT/$name"
    "$BIN" train --config "$config" > "$OUT/$name/console.log" 2>&1 &
    echo "started $name"
}

mapfile -t NAMES < <(printf '%s\n' "${!VARIANTS[@]}" | sort)
for seed in $SEEDS; do
    for variant in "${NAMES[@]}"; do
        while (( $(jobs -rp | wc -l) >= PARALLEL )); do
            wait -n || true
        done
        start_run "$variant" "$seed"
    done
done
wait
echo "All runs finished. Index: $OUT/runs.csv"
