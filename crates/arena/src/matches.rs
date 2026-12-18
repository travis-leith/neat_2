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

/// How a game ended, and the number of legal moves of each side.
pub struct Played<P, A, B> {
    pub position: P,
    pub end: GameEnd,
    /// The legal moves of the first and the second side. Moves of a random opening are not counted.
    pub moves: [u32; 2],
    pub first_state: A,
    pub second_state: B,
}

impl<P, A, B> Played<P, A, B> {
    /// The number of legal moves that `side` made. An illegal move is not counted.
    pub const fn legal_moves(&self, side: Side) -> u32 {
        match side {
            Side::First => self.moves[0],
            Side::Second => self.moves[1],
        }
    }
}

type Result<G, A, B> =
    Played<<G as Game>::Position, <A as Player<G>>::State, <B as Player<G>>::State>;

fn step<G, A, B>(
    first: &A,
    second: &B,
    position: G::Position,
    moves: [u32; 2],
    first_state: A::State,
    second_state: B::State,
) -> Result<G, A, B>
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    match (G::outcome(position), G::side_to_move(position)) {
        (Some(outcome), _) => Played {
            position,
            end: match outcome {
                Outcome::Win(side) => GameEnd::Win(side),
                Outcome::Draw => GameEnd::Draw,
            },
            moves,
            first_state,
            second_state,
        },
        (None, Side::First) => {
            let (mv, first_state) = first.select_move(position, first_state);
            if G::is_legal(position, mv) {
                become step::<G, A, B>(
                    first,
                    second,
                    G::apply(position, mv),
                    [moves[0] + 1, moves[1]],
                    first_state,
                    second_state,
                )
            } else {
                Played {
                    position,
                    end: GameEnd::Disqualified(Side::First),
                    moves,
                    first_state,
                    second_state,
                }
            }
        }
        (None, Side::Second) => {
            let (mv, second_state) = second.select_move(position, second_state);
            if G::is_legal(position, mv) {
                become step::<G, A, B>(
                    first,
                    second,
                    G::apply(position, mv),
                    [moves[0], moves[1] + 1],
                    first_state,
                    second_state,
                )
            } else {
                Played {
                    position,
                    end: GameEnd::Disqualified(Side::Second),
                    moves,
                    first_state,
                    second_state,
                }
            }
        }
    }
}

/// Plays one game from `start` and gives back the player states, so that the next game can reuse them.
/// `first` plays the side that moves first in the game (`Side::First`). The same rules apply to all
/// players: an illegal move disqualifies the player.
pub fn play_from<G, A, B>(
    first: &A,
    second: &B,
    start: G::Position,
    seed: u64,
    first_state: A::State,
    second_state: B::State,
) -> Result<G, A, B>
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    step::<G, A, B>(
        first,
        second,
        start,
        [0, 0],
        first.reset(first_state, derive_seed(seed, 0)),
        second.reset(second_state, derive_seed(seed, 1)),
    )
}

/// Plays one game from the initial position. See `play_from`.
pub fn play_game_with<G, A, B>(
    first: &A,
    second: &B,
    seed: u64,
    first_state: A::State,
    second_state: B::State,
) -> Result<G, A, B>
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    play_from::<G, A, B>(first, second, G::initial(), seed, first_state, second_state)
}

/// The position after `plies` uniformly random legal moves from the initial position. It stops early
/// at the end of a game.
pub fn random_opening<G: Game>(plies: u32, seed: u64) -> G::Position {
    (0..plies).fold(G::initial(), |position, ply| match G::outcome(position) {
        Some(_) => position,
        None => {
            let count = G::legal_moves(position).count() as u64;
            let index = crate::rng::below(derive_seed(seed, u64::from(ply)), count) as usize;
            G::apply(
                position,
                G::legal_moves(position)
                    .nth(index)
                    .expect("index is less than count"),
            )
        }
    })
}

/// Plays one game. `first` moves first. Returns the last position and how the game ended.
pub fn play_game<G, A, B>(first: &A, second: &B, seed: u64) -> (G::Position, GameEnd)
where
    G: Game,
    A: Player<G>,
    B: Player<G>,
{
    let played = play_game_with::<G, A, B>(
        first,
        second,
        seed,
        A::State::default(),
        B::State::default(),
    );
    (played.position, played.end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::RandomPlayer;

    /// A game where each side has `n` moves and every move is legal: a counter that ends at `2n`.
    struct Count;

    impl Game for Count {
        type Position = u32;
        type Move = u8;
        const NAME: &'static str = "count";
        const INPUT_LEN: usize = 1;
        const MOVE_COUNT: usize = 1;
        const MAX_SIDE_MOVES: u32 = 3;
        fn initial() -> u32 {
            0
        }
        fn side_to_move(p: u32) -> Side {
            if p % 2 == 0 {
                Side::First
            } else {
                Side::Second
            }
        }
        fn legal_moves(_: u32) -> impl Iterator<Item = u8> {
            std::iter::once(0)
        }
        fn apply(p: u32, _: u8) -> u32 {
            p + 1
        }
        fn outcome(p: u32) -> Option<Outcome> {
            (p >= 6).then_some(Outcome::Draw)
        }
        fn render(p: u32) -> String {
            p.to_string()
        }
        fn parse_move(_: &str) -> Option<u8> {
            Some(0)
        }
        fn move_hint() -> &'static str {
            ""
        }
        fn encode(p: u32) -> impl Iterator<Item = f64> {
            std::iter::once(f64::from(p))
        }
        fn move_from_index(_: usize) -> u8 {
            0
        }
    }

    #[test]
    fn opening_moves_are_not_counted_for_either_side() {
        let start = random_opening::<Count>(3, 0);
        assert_eq!(start, 3);
        let played = play_from::<Count, _, _>(&RandomPlayer, &RandomPlayer, start, 0, 0, 0);
        // Moves 3 (second side), 4 (first), 5 (second).
        assert_eq!(played.moves, [1, 2]);
    }

    #[test]
    fn random_opening_stops_at_the_end_of_a_game() {
        assert_eq!(random_opening::<Count>(10, 0), 6);
    }
}
