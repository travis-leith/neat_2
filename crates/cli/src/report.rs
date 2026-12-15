//! Oracle measures of one player.

use crate::config::{OracleConfig, PositionSet};
use arena::oracle::{score_games, score_positions};
use arena::rng::derive_seed;
use arena::{Game, Oracle, PerfectPlayer, Player, RandomPlayer, Record};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleReport {
    /// The oracle score on `position_set`.
    pub score: f64,
    /// The position set that the system used. It is never `auto`.
    pub position_set: PositionSet,
    /// `None` for a stateful player.
    pub all_positions: Option<f64>,
    pub perfect_games: f64,
    pub random_games: f64,
    pub vs_perfect: Record,
    pub vs_random: Record,
}

/// The position set to use. A stateful player cannot use all positions, so it uses games against the perfect player.
pub const fn resolve(set: PositionSet, stateful: bool) -> PositionSet {
    match (set, stateful) {
        (PositionSet::Auto | PositionSet::AllPositions, true) => PositionSet::PerfectGames,
        (PositionSet::Auto, false) => PositionSet::AllPositions,
        (set, _) => set,
    }
}

pub fn oracle_report<G, P, O>(
    player: &P,
    oracle: &O,
    config: &OracleConfig,
    seed: u64,
) -> OracleReport
where
    G: Game,
    P: Player<G>,
    O: Oracle<G>,
{
    let position_set = resolve(config.position_set, player.is_stateful());
    let all_positions =
        (!player.is_stateful()).then(|| score_positions::<G, _, _>(player, oracle).fraction());
    let perfect = score_games::<G, _, _, _>(
        player,
        &PerfectPlayer::new(oracle),
        oracle,
        config.games,
        derive_seed(seed, 0),
    );
    let random = score_games::<G, _, _, _>(
        player,
        &RandomPlayer,
        oracle,
        config.games,
        derive_seed(seed, 1),
    );
    let score = match position_set {
        PositionSet::AllPositions => all_positions.unwrap_or(0.0),
        PositionSet::RandomGames => random.score.fraction(),
        PositionSet::PerfectGames | PositionSet::Auto => perfect.score.fraction(),
    };
    OracleReport {
        score,
        position_set,
        all_positions,
        perfect_games: perfect.score.fraction(),
        random_games: random.score.fraction(),
        vs_perfect: perfect.record,
        vs_random: random.record,
    }
}
