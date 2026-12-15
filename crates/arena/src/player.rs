use crate::game::Game;
use crate::rng::below;

/// Anything that selects a move: a bot, a reference player, or a human.
///
/// The state holds the data of a player for one game. The match runner takes a state,
/// gives it to `reset` at the start of each game, and then gives it to the player for each move.
/// A state can own buffers. `reset` can reuse their memory, so that a sequence of games does
/// not allocate memory. A stateless player uses `()`.
pub trait Player<G: Game> {
    type State: Default;

    /// The state at the start of a game. `seed` is the source of all random numbers of the player in this game.
    fn reset(&self, state: Self::State, seed: u64) -> Self::State;

    fn select_move(&self, position: G::Position, state: Self::State) -> (G::Move, Self::State);

    /// True if a move can depend on the earlier moves of the game, not only on the position.
    fn is_stateful(&self) -> bool {
        false
    }
}

/// Selects a legal move uniformly at random.
#[derive(Clone, Copy, Debug, Default)]
pub struct RandomPlayer;

impl<G: Game> Player<G> for RandomPlayer {
    type State = u64;

    fn reset(&self, _state: u64, seed: u64) -> u64 {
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
