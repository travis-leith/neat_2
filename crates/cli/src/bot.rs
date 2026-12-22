//! How a genome becomes a bot: directly (NEAT), or through a substrate that a CPPN develops (HyperNEAT).

use arena::{Game, Geometry, Player};
use hyperneat::{HyperNeatConfig, Substrate};
use neat::{Genome, NetState, Phenotype, StateReset};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Development {
    /// The genome is the network of the bot.
    Direct { state_reset: StateReset },
    /// The genome is a CPPN that computes the weights of a substrate.
    HyperNeat(HyperNeatConfig),
}

/// The genome sizes for `development`: the number of inputs and of outputs of the genome.
pub fn genome_shape<G: Geometry>(development: &Development) -> (u32, u32) {
    match development {
        Development::Direct { .. } => (G::INPUT_LEN as u32, G::MOVE_COUNT as u32),
        Development::HyperNeat(config) => {
            (hyperneat::CPPN_INPUTS, hyperneat::cppn_outputs::<G>(config))
        }
    }
}

#[derive(Clone, Debug)]
pub enum Bot {
    Neat(Phenotype),
    HyperNeat(Substrate),
}

impl Bot {
    pub fn develop<G: Geometry>(genome: &Genome, development: &Development) -> Self {
        match development {
            Development::Direct { state_reset } => {
                Bot::Neat(Phenotype::compile(genome, *state_reset))
            }
            Development::HyperNeat(config) => {
                Bot::HyperNeat(Substrate::develop::<G>(genome, config))
            }
        }
    }
}

impl<G: Game> Player<G> for Bot {
    type State = NetState;

    fn reset(&self, state: NetState, seed: u64) -> NetState {
        match self {
            Bot::Neat(p) => Player::<G>::reset(p, state, seed),
            Bot::HyperNeat(s) => Player::<G>::reset(s, state, seed),
        }
    }

    fn select_move(&self, position: G::Position, state: NetState) -> (G::Move, NetState) {
        match self {
            Bot::Neat(p) => Player::<G>::select_move(p, position, state),
            Bot::HyperNeat(s) => Player::<G>::select_move(s, position, state),
        }
    }

    fn is_stateful(&self) -> bool {
        match self {
            Bot::Neat(p) => Player::<G>::is_stateful(p),
            Bot::HyperNeat(s) => Player::<G>::is_stateful(s),
        }
    }
}
