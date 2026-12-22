use std::fmt::Debug;

/// The two sides of a game. `First` moves first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    First,
    Second,
}

impl Side {
    pub const fn other(self) -> Self {
        match self {
            Side::First => Side::Second,
            Side::Second => Side::First,
        }
    }
}

/// The result of a game under the rules of the game.
/// Disqualification is not part of the game. The match runner handles it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Win(Side),
    Draw,
}

/// A two-player, deterministic, perfect-information, turn-based game.
///
/// Positions are immutable values. A move gives a new position.
pub trait Game {
    type Position: Copy + Debug + Send + Sync;
    /// A move from the move index space of the game. A move can be illegal in a position.
    type Move: Copy + Eq + Debug + Send + Sync;

    /// A short name of the game, for example in saved files.
    const NAME: &'static str;
    /// The length of the position encoding.
    const INPUT_LEN: usize;
    /// The size of the move index space.
    const MOVE_COUNT: usize;
    /// The maximum number of moves that one side can make in one game.
    const MAX_SIDE_MOVES: u32;

    fn initial() -> Self::Position;

    fn side_to_move(position: Self::Position) -> Side;

    fn legal_moves(position: Self::Position) -> impl Iterator<Item = Self::Move>;

    fn is_legal(position: Self::Position, mv: Self::Move) -> bool {
        Self::legal_moves(position).any(|legal| legal == mv)
    }

    /// The position after `mv`. The caller must make sure that `mv` is legal.
    fn apply(position: Self::Position, mv: Self::Move) -> Self::Position;

    /// `None` if the game has not ended.
    fn outcome(position: Self::Position) -> Option<Outcome>;

    /// A text representation of the position for the TUI.
    fn render(position: Self::Position) -> String;

    /// The move that `text` gives, or `None` if the text is malformed.
    /// The parser does not check legality.
    fn parse_move(text: &str) -> Option<Self::Move>;

    /// A short text that tells the human how to enter a move.
    fn move_hint() -> &'static str;

    /// The position from the view of the side to move, as `INPUT_LEN` numbers.
    fn encode(position: Self::Position) -> impl Iterator<Item = f64>;

    /// The move for an index in `0..MOVE_COUNT`.
    fn move_from_index(index: usize) -> Self::Move;
}

/// The board layout of a game, for algorithms that use geometry (for example HyperNEAT).
/// Coordinates are in `[-1, 1]`.
pub trait Geometry: Game {
    /// The number of input planes of the position encoding (for example own marks and opponent marks).
    const PLANES: usize;

    /// The board coordinates `(x, y)` and the plane of encoding input `index`.
    fn input_coordinates(index: usize) -> (f64, f64, usize);

    /// The board coordinates `(x, y)` of move index `index`.
    fn move_coordinates(index: usize) -> (f64, f64);
}
