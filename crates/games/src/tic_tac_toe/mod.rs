//! Standard 3x3 tic-tac-toe. X moves first.
//!
//! Cell `i` is bit `i` of a mask, in row order from the top left (0 to 8).

mod oracle;
mod tactics;

pub use oracle::{Entry, Oracle, Value};
pub use tactics::tactics_task;

use arena::{Game, Geometry, Outcome, Side};

pub const FULL: u16 = 0x1FF;

/// The input key for each cell, in cell order.
const KEYS: [u8; 9] = *b"qweasdzxc";

const LINES: [u16; 8] = [
    0b000_000_111,
    0b000_111_000,
    0b111_000_000,
    0b001_001_001,
    0b010_010_010,
    0b100_100_100,
    0b100_010_001,
    0b001_010_100,
];

pub fn has_line(mask: u16) -> bool {
    LINES.iter().any(|&line| mask & line == line)
}

/// The cell indices of the set bits of `mask`, in increasing order.
pub fn cells(mask: u16) -> impl Iterator<Item = u8> {
    (0..9u8).filter(move |&cell| mask >> cell & 1 == 1)
}

/// One value for each cell: 1 if the cell is in `mask`, otherwise 0.
fn cells_as_bits(mask: u16) -> impl Iterator<Item = f64> {
    (0..9).map(move |cell| f64::from(mask >> cell & 1))
}

/// A position, stored from the view of the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Position {
    own: u16,
    opp: u16,
    x_to_move: bool,
}

impl Position {
    pub const EMPTY: Self = Self {
        own: 0,
        opp: 0,
        x_to_move: true,
    };

    /// The position with these marks. X is to move if both sides have the same number of marks.
    pub const fn from_masks(x: u16, o: u16) -> Self {
        let x_to_move = x.count_ones() == o.count_ones();
        if x_to_move {
            Self {
                own: x,
                opp: o,
                x_to_move,
            }
        } else {
            Self {
                own: o,
                opp: x,
                x_to_move,
            }
        }
    }

    pub const fn x_mask(self) -> u16 {
        if self.x_to_move { self.own } else { self.opp }
    }

    pub const fn o_mask(self) -> u16 {
        if self.x_to_move { self.opp } else { self.own }
    }

    pub const fn empty_mask(self) -> u16 {
        !(self.own | self.opp) & FULL
    }

    /// The position after a move to `cell`. The cell must be empty.
    pub const fn play(self, cell: u8) -> Self {
        Self {
            own: self.opp,
            opp: self.own | 1 << cell,
            x_to_move: !self.x_to_move,
        }
    }
}

/// The tic-tac-toe game. A move is a cell index (0 to 8).
#[derive(Clone, Copy, Debug)]
pub struct TicTacToe;

impl Game for TicTacToe {
    type Position = Position;
    type Move = u8;

    const NAME: &'static str = "tic_tac_toe";
    const INPUT_LEN: usize = 18;
    const MOVE_COUNT: usize = 9;
    const MAX_SIDE_MOVES: u32 = 5;

    fn initial() -> Position {
        Position::EMPTY
    }

    fn side_to_move(position: Position) -> Side {
        if position.x_to_move {
            Side::First
        } else {
            Side::Second
        }
    }

    fn legal_moves(position: Position) -> impl Iterator<Item = u8> {
        cells(position.empty_mask())
    }

    fn is_legal(position: Position, mv: u8) -> bool {
        mv < 9 && position.empty_mask() >> mv & 1 == 1
    }

    fn apply(position: Position, mv: u8) -> Position {
        position.play(mv)
    }

    fn outcome(position: Position) -> Option<Outcome> {
        // Only the side that moved last can have a new line.
        if has_line(position.opp) {
            Some(Outcome::Win(Self::side_to_move(position).other()))
        } else if position.empty_mask() == 0 {
            Some(Outcome::Draw)
        } else {
            None
        }
    }

    fn render(position: Position) -> String {
        let symbol = |cell: u8| match (position.x_mask() >> cell & 1, position.o_mask() >> cell & 1)
        {
            (1, _) => 'X',
            (_, 1) => 'O',
            _ => ' ',
        };
        let row = |r: u8| {
            format!(
                " {} | {} | {}",
                symbol(3 * r),
                symbol(3 * r + 1),
                symbol(3 * r + 2)
            )
        };
        [row(0), row(1), row(2)].join("\n---+---+---\n")
    }

    /// The keys match the board layout: `q w e` is the top row, `a s d` the middle row, and `z x c` the bottom row.
    fn parse_move(text: &str) -> Option<u8> {
        match text.trim().to_ascii_lowercase().as_bytes() {
            [key] => KEYS.iter().position(|k| k == key).map(|cell| cell as u8),
            _ => None,
        }
    }

    fn move_hint() -> &'static str {
        "Keys: q w e / a s d / z x c"
    }

    /// 18 values: inputs 0 to 8 are 1 for each cell of the side to move, and inputs 9 to 17 are 1
    /// for each cell of the other side. All other values are 0.
    fn encode(position: Position) -> impl Iterator<Item = f64> {
        cells_as_bits(position.own).chain(cells_as_bits(position.opp))
    }

    fn move_from_index(index: usize) -> u8 {
        index as u8
    }
}

/// The board coordinates of cell `cell`: x from left (-1) to right (1), y from bottom (-1) to top (1).
fn cell_coordinates(cell: usize) -> (f64, f64) {
    ((cell % 3) as f64 - 1.0, 1.0 - (cell / 3) as f64)
}

/// Plane 0 holds the marks of the side to move, plane 1 the marks of the other side (see `encode`).
impl Geometry for TicTacToe {
    const PLANES: usize = 2;

    fn input_coordinates(index: usize) -> (f64, f64, usize) {
        let (x, y) = cell_coordinates(index % 9);
        (x, y, index / 9)
    }

    fn move_coordinates(index: usize) -> (f64, f64) {
        cell_coordinates(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena::{GameEnd, Player, play_game};

    fn after(moves: &[u8]) -> Position {
        moves.iter().fold(Position::EMPTY, |p, &m| p.play(m))
    }

    #[test]
    fn each_line_wins_for_both_colours() {
        LINES.iter().for_each(|&line| {
            let x = Position::from_masks(line, 0);
            assert_eq!(TicTacToe::outcome(x), Some(Outcome::Win(Side::First)));
            let free = cells(FULL & !line).fold(0u16, |m, c| {
                if m.count_ones() < 3 && !has_line(m | 1 << c) {
                    m | 1 << c
                } else {
                    m
                }
            });
            assert_eq!(free.count_ones(), 3);
            let o = Position::from_masks(free, line);
            assert_eq!(
                TicTacToe::outcome(o),
                Some(Outcome::Win(Side::Second)),
                "line {line:#011b}"
            );
        });
    }

    #[test]
    fn full_board_without_line_is_a_draw() {
        // X O X / X O O / O X X
        let position = after(&[0, 1, 2, 4, 3, 5, 7, 6, 8]);
        assert_eq!(TicTacToe::outcome(position), Some(Outcome::Draw));
    }

    #[test]
    fn game_in_progress_has_no_outcome() {
        assert_eq!(TicTacToe::outcome(after(&[4, 0])), None);
    }

    #[test]
    fn occupied_cell_is_not_legal() {
        let position = after(&[4]);
        assert!(!TicTacToe::is_legal(position, 4));
        assert!(TicTacToe::is_legal(position, 0));
        assert!(!TicTacToe::is_legal(position, 9));
    }

    struct Fixed(u8);

    impl Player<TicTacToe> for Fixed {
        type State = ();
        fn reset(&self, _: (), _: u64) {}
        fn select_move(&self, _: Position, _: ()) -> (u8, ()) {
            (self.0, ())
        }
    }

    #[test]
    fn move_to_occupied_cell_disqualifies() {
        // The second player selects the cell that the first player took.
        let (_, end) = play_game::<TicTacToe, _, _>(&Fixed(4), &Fixed(4), 0);
        assert_eq!(end, GameEnd::Disqualified(Side::Second));
    }

    #[test]
    fn legal_moves_do_not_count_the_illegal_move() {
        let played = arena::play_game_with::<TicTacToe, _, _>(&Fixed(4), &Fixed(4), 0, (), ());
        assert_eq!(
            (
                played.legal_moves(Side::First),
                played.legal_moves(Side::Second)
            ),
            (1, 0)
        );
    }

    fn bits(cells: &[usize]) -> Vec<f64> {
        (0..9)
            .map(|c| f64::from(u8::from(cells.contains(&c))))
            .collect()
    }

    #[test]
    fn encoding_is_from_the_view_of_the_side_to_move() {
        // X: 0. O: 8. X to move.
        assert!(TicTacToe::encode(after(&[0, 8])).eq(bits(&[0]).into_iter().chain(bits(&[8]))));
        // X: 0, 4. O: 8. O to move.
        assert!(
            TicTacToe::encode(after(&[0, 8, 4])).eq(bits(&[8]).into_iter().chain(bits(&[0, 4])))
        );
    }

    #[test]
    fn parser_maps_keys_to_cells_by_layout() {
        assert_eq!(TicTacToe::parse_move(" q "), Some(0));
        assert_eq!(TicTacToe::parse_move("S"), Some(4));
        assert_eq!(TicTacToe::parse_move("c"), Some(8));
        assert_eq!(TicTacToe::parse_move("1"), None);
        assert_eq!(TicTacToe::parse_move("qw"), None);
        assert_eq!(TicTacToe::parse_move(""), None);
    }

    #[test]
    fn render_shows_marks_and_blank_empty_cells() {
        let text = TicTacToe::render(after(&[0, 4]));
        assert_eq!(
            text,
            " X |   |  \n---+---+---\n   | O |  \n---+---+---\n   |   |  "
        );
    }
}
