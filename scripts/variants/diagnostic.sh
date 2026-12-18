# Variant set for scripts/sweep.sh: diagnostic runs with the oracle fitness (run.fitness = "oracle").
# They tune NEAT with direct supervision. Each variant changes NEAT settings from the defaults
# (see configs/tic_tac_toe.toml). Progress here is slow: use long runs (SECONDS_PER_RUN=3600).
# shellcheck disable=SC2034
RUN_SETTINGS='fitness = "oracle"'
declare -A VARIANTS=(
    [baseline]=""
    [threshold_min_0.1]=$'[neat]\nthreshold_min = 0.1'
    [threshold_min_0.001]=$'[neat]\nthreshold_min = 0.001'
    [target_species_20]=$'[neat]\ntarget_species = 20'
)
