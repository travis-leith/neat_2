use crate::game::Game;
use crate::rng::below;

/// Anything that selects a move: a bot, a reference player, or a human.
///
/// The match runner makes a clean state at the start of each game and gives it
/// to the player for each move. A stateless player uses `()`.
pub trait Player<G: Game> {
    type State;

    /// The state at the start of a game. `seed` is the source of all random numbers of the player in this game.
    fn new_state(&self, seed: u64) -> Self::State;

    fn select_move(&self, position: G::Position, state: Self::State) -> (G::Move, Self::State);
}

/// Selects a legal move uniformly at random.
#[derive(Clone, Copy, Debug, Default)]
pub struct RandomPlayer;

impl<G: Game> Player<G> for RandomPlayer {
    type State = u64;

    fn new_state(&self, seed: u64) -> u64 {
        seed
    }

    fn select_move(&self, position: G::Position, state: u64) -> (G::Move, u64) {
        let count = G::legal_moves(position).count() as u64;
        let mv = G::legal_moves(position)
            .nth(below(state, count) as usize)
            .expect("a position that is not terminal has a legal move");
        (mv, state.wrapping_add(1))
    }
}
