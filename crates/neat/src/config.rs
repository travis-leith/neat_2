use serde::{Deserialize, Serialize};

/// An activation function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// `1 / (1 + exp(-4.9 x))`, as in the original NEAT paper.
    SteepenedSigmoid,
    Sigmoid,
    Tanh,
    Relu,
    Identity,
    /// `exp(-x²)`: a symmetric bump. Common in CPPNs (HyperNEAT).
    Gaussian,
    /// `sin(x)`: a repeating pattern. Common in CPPNs.
    Sine,
    /// `|x|`: a symmetric response.
    Abs,
}

impl Activation {
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Activation::SteepenedSigmoid => 1.0 / (1.0 + (-4.9 * x).exp()),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.tanh(),
            Activation::Relu => x.max(0.0),
            Activation::Identity => x,
            Activation::Gaussian => (-x * x).exp(),
            Activation::Sine => x.sin(),
            Activation::Abs => x.abs(),
        }
    }
}

/// When a recurrent network sets its node values to 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateReset {
    /// At the start of each game. The network keeps memory between the moves of one game.
    PerGame,
    /// At the start of each move. The network has no memory between moves.
    PerMove,
}

/// All NEAT parameters. The descriptions of the parameters are in `configs/tic_tac_toe.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NeatConfig {
    pub population_size: usize,
    pub activation: Activation,
    pub output_activation: Activation,
    pub node_activations: Vec<Activation>,
    pub activation_mutation_rate: f64,
    pub allow_recurrent: bool,
    pub state_reset: StateReset,
    pub weight_init_std: f64,
    pub weight_limit: f64,
    pub weight_mutations: f64,
    pub weight_replace_rate: f64,
    pub weight_perturb_std: f64,
    pub add_connection_rate: f64,
    pub add_connection_attempts: u64,
    pub add_node_rate: f64,
    pub disable_rate: f64,
    pub enable_rate: f64,
    pub prune_connection_rate: f64,
    pub prune_node_rate: f64,
    pub crossover_rate: f64,
    pub disable_inherited_rate: f64,
    pub excess_coefficient: f64,
    pub disjoint_coefficient: f64,
    pub weight_coefficient: f64,
    pub small_genome_size: usize,
    pub compatibility_threshold: f64,
    pub target_species: usize,
    pub threshold_factor: f64,
    pub threshold_min: f64,
    pub stagnation_limit: u32,
    pub elitism_min_species_size: usize,
    pub survival_fraction: f64,
    /// The leader of a species (its elite) and of the population (protected from stagnation) is the
    /// best genome. If the best genome is at least `champion_min_age` generations old, the leader is
    /// the youngest genome with a fitness of at least the best fitness minus `champion_tolerance`.
    /// With both 0, a younger genome with equal fitness replaces an old one (neutral drift).
    pub champion_tolerance: f64,
    pub champion_min_age: u32,
    pub size_penalty: f64,
    pub size_penalty_threshold: f64,
}

impl Default for NeatConfig {
    fn default() -> Self {
        Self {
            population_size: 500,
            activation: Activation::Relu,
            output_activation: Activation::Identity,
            node_activations: Vec::new(),
            activation_mutation_rate: 0.0,
            allow_recurrent: false,
            state_reset: StateReset::PerGame,
            weight_init_std: 1.0,
            weight_limit: 8.0,
            weight_mutations: 5.0,
            weight_replace_rate: 0.1,
            weight_perturb_std: 0.5,
            add_connection_rate: 0.03,
            add_connection_attempts: 20,
            add_node_rate: 0.02,
            disable_rate: 0.0,
            enable_rate: 0.01,
            prune_connection_rate: 0.05,
            prune_node_rate: 0.05,
            crossover_rate: 0.75,
            disable_inherited_rate: 0.5,
            excess_coefficient: 1.0,
            disjoint_coefficient: 1.0,
            weight_coefficient: 0.4,
            small_genome_size: 20,
            compatibility_threshold: 3.0,
            target_species: 10,
            threshold_factor: 1.1,
            threshold_min: 0.01,
            stagnation_limit: 20,
            elitism_min_species_size: 5,
            survival_fraction: 0.2,
            champion_tolerance: 0.0,
            champion_min_age: 0,
            size_penalty: 0.001,
            size_penalty_threshold: 500.0,
        }
    }
}
