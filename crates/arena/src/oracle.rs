//! Oracle-based measures of play quality. Selection never uses them.

use crate::game::{Game, Side};
use crate::matches::{Record, play_game_with};
use crate::player::Player;
use crate::rng::{below, derive_seed};
use serde::{Deserialize, Serialize};

/// A game-specific source of truth about perfect moves.
pub trait Oracle<G: Game> {
    /// The perfect moves in `position`. Empty if the position is terminal.
    fn perfect_moves(&self, position: G::Position) -> impl Iterator<Item = G::Move>;

    /// All reachable positions that are not terminal, in a fixed order.
    fn positions(&self) -> impl Iterator<Item = G::Position>;
}

/// Selects a perfect move from the oracle, uniformly at random between equal perfect moves.
pub struct PerfectPlayer<'a, O> {
    oracle: &'a O,
}

impl<'a, O> PerfectPlayer<'a, O> {
    pub const fn new(oracle: &'a O) -> Self {
        Self { oracle }
    }
}

impl<G: Game, O: Oracle<G>> Player<G> for PerfectPlayer<'_, O> {
    type State = u64;

    fn reset(&self, _state: u64, seed: u64) -> u64 {
        seed
    }

    fn select_move(&self, position: G::Position, state: u64) -> (G::Move, u64) {
        let count = self.oracle.perfect_moves(position).count() as u64;
        let mv = self
            .oracle
            .perfect_moves(position)
            .nth(below(state, count) as usize)
            .expect("the match runner asks for a move only in a position that is not terminal");
        (mv, state.wrapping_add(1))
    }
}

/// The number of perfect moves and of legal moves in a set of scored moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Score {
    pub perfect: u32,
    pub legal: u32,
    pub total: u32,
}

impl Score {
    pub fn fraction(self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            f64::from(self.perfect) / f64::from(self.total)
        }
    }

    /// The fraction of legal moves. Legality comes from the rules of the game, not from the oracle.
    pub fn legal_fraction(self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            f64::from(self.legal) / f64::from(self.total)
        }
    }

    const fn with(self, perfect: bool, legal: bool) -> Self {
        Self {
            perfect: self.perfect + perfect as u32,
            legal: self.legal + legal as u32,
            total: self.total + 1,
        }
    }

    const fn plus(self, other: Self) -> Self {
        Self {
            perfect: self.perfect + other.perfect,
            legal: self.legal + other.legal,
            total: self.total + other.total,
        }
    }
}

/// A player that also scores each of its moves against the oracle.
struct Scored<'a, P, O> {
    player: &'a P,
    oracle: &'a O,
}

impl<G: Game, P: Player<G>, O: Oracle<G>> Player<G> for Scored<'_, P, O> {
    type State = (P::State, Score);

    fn reset(&self, (state, _): Self::State, seed: u64) -> Self::State {
        (self.player.reset(state, seed), Score::default())
    }

    fn select_move(
        &self,
        position: G::Position,
        (state, score): Self::State,
    ) -> (G::Move, Self::State) {
        let (mv, state) = self.player.select_move(position, state);
        let perfect = self.oracle.perfect_moves(position).any(|m| m == mv);
        (mv, (state, score.with(perfect, G::is_legal(position, mv))))
    }

    fn is_stateful(&self) -> bool {
        self.player.is_stateful()
    }
}

/// Method A: the score on all reachable positions that are not terminal.
/// Each position starts from a clean state, so this method is correct only for a stateless player.
pub fn score_positions<G, P, O>(player: &P, oracle: &O) -> Score
where
    G: Game,
    P: Player<G>,
    O: Oracle<G>,
{
    let (score, _) = oracle.positions().fold(
        (Score::default(), P::State::default()),
        |(score, state), position| {
            let (mv, state) = player.select_move(position, player.reset(state, 0));
            let perfect = oracle.perfect_moves(position).any(|m| m == mv);
            (score.with(perfect, G::is_legal(position, mv)), state)
        },
    );
    score
}

/// The result of method B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GamesResult {
    pub score: Score,
    pub record: Record,
}

/// Method B: the score on the positions along played games against `opponent`.
/// The player moves first in the even games. A disqualification ends the game.
pub fn score_games<G, P, Q, O>(
    player: &P,
    opponent: &Q,
    oracle: &O,
    games: u32,
    seed: u64,
) -> GamesResult
where
    G: Game,
    P: Player<G>,
    Q: Player<G>,
    O: Oracle<G>,
{
    let scored = Scored { player, oracle };
    let start = (
        GamesResult::default(),
        Default::default(),
        Q::State::default(),
    );
    let (result, _, _) = (0..games).fold(start, |(result, mine, theirs), game| {
        let game_seed = derive_seed(seed, u64::from(game));
        let (end, side, mine, theirs) = if game % 2 == 0 {
            let played = play_game_with::<G, _, _>(&scored, opponent, game_seed, mine, theirs);
            (
                played.end,
                Side::First,
                played.first_state,
                played.second_state,
            )
        } else {
            let played = play_game_with::<G, _, _>(opponent, &scored, game_seed, theirs, mine);
            (
                played.end,
                Side::Second,
                played.second_state,
                played.first_state,
            )
        };
        let (_, game_score): &(P::State, Score) = &mine;
        let result = GamesResult {
            score: result.score.plus(*game_score),
            record: result.record.with(end, side),
        };
        (result, mine, theirs)
    });
    result
}
