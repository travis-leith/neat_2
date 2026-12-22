//! The run configuration. `configs/tic_tac_toe.toml` describes each parameter.

use crate::bot::Development;
use coevo::CoevoConfig;
use hyperneat::HyperNeatConfig;
use neat::NeatConfig;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// The algorithm that evolves the bots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Algorithm {
    /// NEAT: the genome is the network of the bot.
    Neat,
    /// HyperNEAT: NEAT evolves a CPPN that computes the weights of a substrate (see `[hyperneat]`).
    Hyperneat,
}

/// Where the selection fitness comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitnessSource {
    /// Competitive coevolution: games between evolved players. The oracle has no effect on selection.
    Coevolution,
    /// Diagnostic only: the fraction of correct moves on the tactics task of the game.
    Tactics,
    /// Diagnostic only: the fraction of perfect moves on all reachable positions.
    Oracle,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    pub algorithm: Algorithm,
    pub fitness: FitnessSource,
    pub name: String,
    pub seed: u64,
    pub threads: usize,
    pub max_generations: u32,
    pub max_seconds: Option<u64>,
    pub target_oracle_score: Option<f64>,
    pub checkpoint_interval: u32,
    pub output_dir: PathBuf,
    pub progress_interval_seconds: f64,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::Neat,
            fitness: FitnessSource::Coevolution,
            name: "tic_tac_toe".to_string(),
            seed: 0,
            threads: 0,
            max_generations: 500,
            max_seconds: None,
            target_oracle_score: None,
            checkpoint_interval: 10,
            output_dir: PathBuf::from("runs"),
            progress_interval_seconds: 1.0,
        }
    }
}

/// The positions that the oracle score uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionSet {
    /// `all_positions` for a stateless player, and `perfect_games` for a stateful player.
    Auto,
    /// Method A: all reachable positions that are not terminal.
    AllPositions,
    /// Method B: the positions of the player in games against the perfect player.
    PerfectGames,
    /// Method B: the positions of the player in games against the random player.
    RandomGames,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OracleConfig {
    pub position_set: PositionSet,
    pub games: u32,
    /// The system calculates the oracle score of each genome after each N generations. 0 means never.
    pub population_interval: u32,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            position_set: PositionSet::Auto,
            games: 100,
            population_interval: 50,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub run: RunConfig,
    pub coevolution: CoevoConfig,
    pub oracle: OracleConfig,
    pub neat: NeatConfig,
    pub hyperneat: HyperNeatConfig,
}

impl Config {
    /// How the genomes of this run become bots.
    pub fn development(&self) -> Development {
        match self.run.algorithm {
            Algorithm::Neat => Development::Direct {
                state_reset: self.neat.state_reset,
            },
            Algorithm::Hyperneat => Development::HyperNeat(self.hyperneat.clone()),
        }
    }
}
