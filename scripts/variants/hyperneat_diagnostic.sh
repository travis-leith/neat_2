# Variant set for scripts/sweep.sh: HyperNEAT (1 hidden plane) with the oracle fitness. The variants test the
# strength of CPPN mutation. Use long runs: SECONDS_PER_RUN=1800 SEEDS="1 2".
# shellcheck disable=SC2034
RUN_SETTINGS=$'algorithm = "hyperneat"\nfitness = "oracle"'

# The [neat] section of each variant: the CPPN settings of configs/hyperneat_oracle.toml, with the given
# weight_mutations, weight_perturb_std, and activation_mutation_rate.
neat_block() {
    printf '[neat]\nnode_activations = ["gaussian", "sine", "tanh", "abs", "identity", "relu"]\noutput_activation = "tanh"\nweight_mutations = %s\nweight_perturb_std = %s\nactivation_mutation_rate = %s' "$1" "$2" "$3"
}

declare -A VARIANTS=(
    [baseline]="$(neat_block 5.0 0.5 0.1)"
    [mutations_1]="$(neat_block 1.0 0.5 0.1)"
    [mutations_2_std_0.2]="$(neat_block 2.0 0.2 0.1)"
    [std_0.1]="$(neat_block 5.0 0.1 0.1)"
    [activation_0.02]="$(neat_block 5.0 0.5 0.02)"
    [gentle]="$(neat_block 1.0 0.1 0.02)"
)
