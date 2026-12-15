use crate::game::{Game, Outcome, Side};
use crate::player::Player;
use crate::rng::derive_seed;

/// How a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEnd {
    Win(Side),
    Draw,
    /// The side selected an illegal move and lost the game.
    Disqualified(Side),
}

impl GameEnd {
    pub const fn winner(self) -> Option<Side> {
        match self {
            GameEnd::Win(side) => Some(side),
            GameEnd::Disqualified(side) => Some(side.other()),
            GameEnd::Draw => None,
        }
    }
}

fn step<G, A, B>(
    first: &A,
    second: &B,
    position: G::Position,
    first_state: A::State,
    second_state: B::State,
) -> (G::Position, GameEnd)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    match (G::outcome(position), G::side_to_move(position)) {
        (Some(Outcome::Win(side)), _) => (position, GameEnd::Win(side)),
        (Some(Outcome::Draw), _) => (position, GameEnd::Draw),
        (None, Side::First) => {
            let (mv, first_state) = first.select_move(position, first_state);
            if G::is_legal(position, mv) {
                become step::<G, A, B>(
                    first,
                    second,
                    G::apply(position, mv),
                    first_state,
                    second_state,
                )
            } else {
                (position, GameEnd::Disqualified(Side::First))
            }
        }
        (None, Side::Second) => {
            let (mv, second_state) = second.select_move(position, second_state);
            if G::is_legal(position, mv) {
                become step::<G, A, B>(
                    first,
                    second,
                    G::apply(position, mv),
                    first_state,
                    second_state,
                )
            } else {
                (position, GameEnd::Disqualified(Side::Second))
            }
        }
    }
}

/// Plays one game. `first` moves first. Returns the last position and how the game ended.
///
/// The same rules apply to all players: an illegal move disqualifies the player.
pub fn play_game<G, A, B>(first: &A, second: &B, seed: u64) -> (G::Position, GameEnd)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    step::<G, A, B>(
        first,
        second,
        G::initial(),
        first.new_state(derive_seed(seed, 0)),
        second.new_state(derive_seed(seed, 1)),
    )
}
