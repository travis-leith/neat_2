use crate::game::{Game, Outcome, Side};
use crate::player::Player;
use crate::rng::derive_seed;
use serde::{Deserialize, Serialize};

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

/// The results of a player in a set of games.
/// `wins` includes wins by disqualification of the opponent. `losses` does not include disqualifications.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub disqualifications: u32,
}

impl Record {
    pub const fn games(self) -> u32 {
        self.wins + self.draws + self.losses + self.disqualifications
    }

    /// The record after one more game. `side` is the side of the player in that game.
    pub fn with(self, end: GameEnd, side: Side) -> Self {
        match end {
            GameEnd::Draw => Self {
                draws: self.draws + 1,
                ..self
            },
            GameEnd::Disqualified(loser) if loser == side => Self {
                disqualifications: self.disqualifications + 1,
                ..self
            },
            _ if end.winner() == Some(side) => Self {
                wins: self.wins + 1,
                ..self
            },
            _ => Self {
                losses: self.losses + 1,
                ..self
            },
        }
    }

    pub const fn plus(self, other: Self) -> Self {
        Self {
            wins: self.wins + other.wins,
            draws: self.draws + other.draws,
            losses: self.losses + other.losses,
            disqualifications: self.disqualifications + other.disqualifications,
        }
    }
}

fn step<G, A, B>(
    first: &A,
    second: &B,
    position: G::Position,
    first_state: A::State,
    second_state: B::State,
) -> (G::Position, GameEnd, A::State, B::State)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    match (G::outcome(position), G::side_to_move(position)) {
        (Some(Outcome::Win(side)), _) => (position, GameEnd::Win(side), first_state, second_state),
        (Some(Outcome::Draw), _) => (position, GameEnd::Draw, first_state, second_state),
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
                (
                    position,
                    GameEnd::Disqualified(Side::First),
                    first_state,
                    second_state,
                )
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
                (
                    position,
                    GameEnd::Disqualified(Side::Second),
                    first_state,
                    second_state,
                )
            }
        }
    }
}

/// Plays one game and gives back the player states, so that the next game can reuse them.
/// `first` moves first. The same rules apply to all players: an illegal move disqualifies the player.
pub fn play_game_with<G, A, B>(
    first: &A,
    second: &B,
    seed: u64,
    first_state: A::State,
    second_state: B::State,
) -> (G::Position, GameEnd, A::State, B::State)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    step::<G, A, B>(
        first,
        second,
        G::initial(),
        first.reset(first_state, derive_seed(seed, 0)),
        second.reset(second_state, derive_seed(seed, 1)),
    )
}

/// Plays one game. `first` moves first. Returns the last position and how the game ended.
pub fn play_game<G, A, B>(first: &A, second: &B, seed: u64) -> (G::Position, GameEnd)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    let (position, end, _, _) = play_game_with::<G, A, B>(
        first,
        second,
        seed,
        A::State::default(),
        B::State::default(),
    );
    (position, end)
}
