#!/usr/bin/env bash
# Settings exploration: runs each variant with each seed, a few runs at the same time.
#
# Each run gets its own directory <OUT>/<variant>_seed<seed>/ with metrics.csv.
# <OUT>/runs.csv lists all runs: run name, variant, seed, and the changed settings.
# A variant changes only the settings in its entry below. All other settings have their defaults.
#
# Environment variables (defaults in brackets):
#   OUT [runs/sweep]  SECONDS_PER_RUN [600]  PARALLEL [4]  THREADS [4]  SEEDS ["1 2"]
#
# Ctrl+C stops all running runs. Each one writes a checkpoint. Runs that did not start are skipped.

set -euo pipefail

OUT=${OUT:-runs/sweep}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-600}
PARALLEL=${PARALLEL:-4}
THREADS=${THREADS:-4}
SEEDS=${SEEDS:-"1 2"}

declare -A VARIANTS=(
    [baseline]=""
    [perturb_std_0.05]=$'[neat]\nweight_perturb_std = 0.05'
    [perturb_std_0.5]=$'[neat]\nweight_perturb_std = 0.5'
    [weight_rate_0.02]=$'[neat]\nweight_mutation_rate = 0.02'
    [weight_rate_0.2]=$'[neat]\nweight_mutation_rate = 0.2'
    [opponents_30]=$'[coevolution]\npopulation_opponents = 30'
    [no_size_penalty]=$'[neat]\nsize_penalty = 0.0'
    [loss_points_0.3]=$'[coevolution.points]\nloss = 0.3'
)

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
