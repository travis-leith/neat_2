//! Supervised tasks for diagnostic training. A task is a set of positions, each with the moves that
//! count as correct. Coevolution never uses a task.

use crate::game::Game;
use crate::oracle::Oracle;
use crate::player::Player;

pub struct Task<G: Game> {
    pub cases: Vec<(G::Position, Vec<G::Move>)>,
}

impl<G: Game> Task<G> {
    /// All reachable positions that are not terminal, with their perfect moves.
    pub fn from_oracle<O: Oracle<G>>(oracle: &O) -> Self {
        Self {
            cases: oracle
                .positions()
                .map(|p| (p, oracle.perfect_moves(p).collect()))
                .collect(),
        }
    }

    /// The fraction of positions in which `player` selects a correct move. Each position starts from a
    /// clean player state, so for a stateful player this measures only its first move after a reset.
    pub fn score<P: Player<G>>(&self, player: &P) -> f64 {
        let (correct, _) = self.cases.iter().fold(
            (0usize, P::State::default()),
            |(correct, state), (position, moves)| {
                let (mv, state) = player.select_move(*position, player.reset(state, 0));
                (correct + usize::from(moves.contains(&mv)), state)
            },
        );
        correct as f64 / self.cases.len().max(1) as f64
    }
}
