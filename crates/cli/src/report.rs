//! Oracle measures of one player.

use crate::config::{OracleConfig, PositionSet};
use arena::oracle::{Score, score_games, score_positions};
use arena::rng::derive_seed;
use arena::{Game, Oracle, PerfectPlayer, Player, RandomPlayer, Record};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleReport {
    /// The oracle score on `position_set`.
    pub score: f64,
    /// The fraction of legal moves on `position_set`.
    pub legal: f64,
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
    let all = (!player.is_stateful()).then(|| score_positions::<G, _, _>(player, oracle));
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
    let chosen = match position_set {
        PositionSet::AllPositions => all.unwrap_or_default(),
        PositionSet::RandomGames => random.score,
        PositionSet::PerfectGames | PositionSet::Auto => perfect.score,
    };
    OracleReport {
        score: chosen.fraction(),
        legal: chosen.legal_fraction(),
        position_set,
        all_positions: all.map(Score::fraction),
        perfect_games: perfect.score.fraction(),
        random_games: random.score.fraction(),
        vs_perfect: perfect.record,
        vs_random: random.record,
    }
}

/// Only the oracle score and the legal fraction on the position set of `config`. This is cheaper than
/// `oracle_report`, because it plays games only if the position set needs them.
pub fn oracle_score<G, P, O>(player: &P, oracle: &O, config: &OracleConfig, seed: u64) -> Score
where
    G: Game,
    P: Player<G>,
    O: Oracle<G>,
{
    match resolve(config.position_set, player.is_stateful()) {
        PositionSet::AllPositions => score_positions::<G, _, _>(player, oracle),
        PositionSet::RandomGames => {
            score_games::<G, _, _, _>(
                player,
                &RandomPlayer,
                oracle,
                config.games,
                derive_seed(seed, 1),
            )
            .score
        }
        PositionSet::PerfectGames | PositionSet::Auto => {
            score_games::<G, _, _, _>(
                player,
                &PerfectPlayer::new(oracle),
                oracle,
                config.games,
                derive_seed(seed, 0),
            )
            .score
        }
    }
}
