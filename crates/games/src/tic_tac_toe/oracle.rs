use super::{FULL, Position, TicTacToe, cells, has_line};
use arena::{Game, Outcome};

const TABLE_SIZE: usize = 19_683; // 3^9

/// The game-theoretic value of a position for the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value {
    Loss,
    Draw,
    Win,
}

impl Value {
    pub const fn flip(self) -> Self {
        match self {
            Value::Loss => Value::Win,
            Value::Draw => Value::Draw,
            Value::Win => Value::Loss,
        }
    }
}

/// The oracle data for one reachable position that is not terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub value: Value,
    /// A mask of the perfect moves.
    pub perfect: u16,
}

fn decode(index: usize) -> (u16, u16) {
    let (x, o, _) = (0..9).fold((0u16, 0u16, index), |(x, o, rest), cell| match rest % 3 {
        1 => (x | 1 << cell, o, rest / 3),
        2 => (x, o | 1 << cell, rest / 3),
        _ => (x, o, rest / 3),
    });
    (x, o)
}

fn index(x: u16, o: u16) -> usize {
    (0..9).rev().fold(0, |acc, cell| {
        acc * 3 + usize::from(x >> cell & 1) + 2 * usize::from(o >> cell & 1)
    })
}

/// True if legal play from the empty board can reach this board.
pub(super) fn is_reachable(x: u16, o: u16) -> bool {
    let (xs, os) = (x.count_ones(), o.count_ones());
    let counts_ok = xs == os || xs == os + 1;
    let (x_line, o_line) = (has_line(x), has_line(o));
    x & o == 0
        && counts_ok
        && !(x_line && o_line)
        && (!x_line || xs == os + 1)
        && (!o_line || xs == os)
}

/// The value of a position for the side to move.
/// Plain recursion is permitted here, because the depth is at most 9.
fn negamax(position: Position) -> Value {
    match TicTacToe::outcome(position) {
        // The side that moved last made the line, so the side to move lost.
        Some(Outcome::Win(_)) => Value::Loss,
        Some(Outcome::Draw) => Value::Draw,
        None => cells(position.empty_mask())
            .try_fold(Value::Loss, |best, cell| {
                match negamax(position.play(cell)).flip() {
                    Value::Win => Err(Value::Win),
                    value => Ok(best.max(value)),
                }
            })
            .unwrap_or_else(|win| win),
    }
}

/// The value of a move for the side that makes it.
fn move_value(position: Position, cell: u8) -> Value {
    negamax(position.play(cell)).flip()
}

fn solve(position: Position) -> Entry {
    let scored = || cells(position.empty_mask()).map(|cell| (cell, move_value(position, cell)));
    let value = scored()
        .map(|(_, value)| value)
        .max()
        .expect("position is not terminal");
    let perfect = scored()
        .filter(|&(_, v)| v == value)
        .fold(0, |mask, (cell, _)| mask | 1 << cell);
    Entry { value, perfect }
}

fn solve_board((x, o): (u16, u16)) -> Option<Entry> {
    let terminal = has_line(x) || has_line(o) || (x | o) == FULL;
    (is_reachable(x, o) && !terminal).then(|| solve(Position::from_masks(x, o)))
}

/// A complete solution of tic-tac-toe.
///
/// The table index is the base-3 number of the board (0 empty, 1 X, 2 O for each cell).
/// Unreachable and terminal boards have no entry.
pub struct Oracle {
    table: Box<[Option<Entry>]>,
}

impl Oracle {
    pub fn new() -> Self {
        Self {
            table: (0..TABLE_SIZE)
                .map(|index| solve_board(decode(index)))
                .collect(),
        }
    }

    /// The entry for `position`, or `None` if the position is terminal.
    pub fn entry(&self, position: Position) -> Option<Entry> {
        self.table[index(position.x_mask(), position.o_mask())]
    }

    /// All reachable positions that are not terminal, with their entries, in table order.
    pub fn entries(&self) -> impl Iterator<Item = (Position, Entry)> + '_ {
        self.table.iter().enumerate().filter_map(|(index, entry)| {
            entry.map(|entry| {
                let (x, o) = decode(index);
                (Position::from_masks(x, o), entry)
            })
        })
    }
}

impl Default for Oracle {
    fn default() -> Self {
        Self::new()
    }
}

impl arena::Oracle<TicTacToe> for Oracle {
    fn perfect_moves(&self, position: Position) -> impl Iterator<Item = u8> {
        cells(self.entry(position).map_or(0, |entry| entry.perfect))
    }

    fn positions(&self) -> impl Iterator<Item = Position> {
        self.entries().map(|(position, _)| position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::LazyLock;

    static ORACLE: LazyLock<Oracle> = LazyLock::new(Oracle::new);

    fn reachable_from(position: Position) -> Vec<Position> {
        let children: Vec<Position> = match TicTacToe::outcome(position) {
            Some(_) => Vec::new(),
            None => cells(position.empty_mask())
                .flat_map(|cell| reachable_from(position.play(cell)))
                .collect(),
        };
        std::iter::once(position).chain(children).collect()
    }

    #[test]
    fn index_and_decode_are_inverse() {
        assert!((0..TABLE_SIZE).all(|i| {
            let (x, o) = decode(i);
            index(x, o) == i
        }));
    }

    #[test]
    fn reachable_rule_matches_play_from_the_empty_board() {
        let played: HashSet<(u16, u16)> = reachable_from(Position::EMPTY)
            .into_iter()
            .map(|p| (p.x_mask(), p.o_mask()))
            .collect();
        let by_rule: HashSet<(u16, u16)> = (0..TABLE_SIZE)
            .map(decode)
            .filter(|&(x, o)| is_reachable(x, o))
            .collect();
        assert_eq!(played.len(), 5_478);
        assert_eq!(played, by_rule);
    }

    #[test]
    fn oracle_has_all_reachable_positions_that_are_not_terminal() {
        assert_eq!(ORACLE.entries().count(), 4_520);
    }

    #[test]
    fn empty_board_is_a_draw_and_every_first_move_is_perfect() {
        let entry = ORACLE
            .entry(Position::EMPTY)
            .expect("empty board has an entry");
        assert_eq!(entry.value, Value::Draw);
        assert_eq!(entry.perfect, FULL);
    }

    #[test]
    fn winning_move_is_the_only_perfect_move() {
        // X: 0, 1. O: 3, 4. X to move. Only cell 2 wins, and O threatens 5.
        let position = Position::from_masks(0b011, 0b011_000);
        let entry = ORACLE.entry(position).expect("position is not terminal");
        assert_eq!(
            entry,
            Entry {
                value: Value::Win,
                perfect: 1 << 2
            }
        );
    }

    #[test]
    fn corner_opening_needs_the_centre_reply() {
        let position = Position::EMPTY.play(0);
        let entry = ORACLE.entry(position).expect("position is not terminal");
        assert_eq!(
            entry,
            Entry {
                value: Value::Draw,
                perfect: 1 << 4
            }
        );
    }

    const GAMES: u64 = 2_000;

    #[test]
    fn perfect_player_never_loses_against_random_player() {
        let perfect = arena::PerfectPlayer::new(&*ORACLE);
        (0..GAMES).for_each(|seed| {
            let (_, as_first) =
                arena::play_game::<TicTacToe, _, _>(&perfect, &arena::RandomPlayer, seed);
            let (_, as_second) =
                arena::play_game::<TicTacToe, _, _>(&arena::RandomPlayer, &perfect, seed);
            assert_ne!(as_first.winner(), Some(arena::Side::Second), "seed {seed}");
            assert_ne!(as_second.winner(), Some(arena::Side::First), "seed {seed}");
        });
    }

    #[test]
    fn perfect_player_draws_against_itself() {
        let perfect = arena::PerfectPlayer::new(&*ORACLE);
        (0..GAMES).for_each(|seed| {
            let (_, end) = arena::play_game::<TicTacToe, _, _>(&perfect, &perfect, seed);
            assert_eq!(end, arena::GameEnd::Draw, "seed {seed}");
        });
    }

    #[test]
    fn perfect_player_varies_between_equal_moves() {
        use arena::Player;
        let perfect = arena::PerfectPlayer::new(&*ORACLE);
        let first_moves: HashSet<u8> = (0..100)
            .map(|seed| Player::<TicTacToe>::select_move(&perfect, Position::EMPTY, seed).0)
            .collect();
        assert_eq!(first_moves.len(), 9);
    }

    #[test]
    fn perfect_player_scores_one_and_random_player_scores_less() {
        let perfect = arena::PerfectPlayer::new(&*ORACLE);
        let all = arena::oracle::score_positions::<TicTacToe, _, _>(&perfect, &*ORACLE);
        assert_eq!((all.perfect, all.legal, all.total), (4_520, 4_520, 4_520));
        let games = arena::oracle::score_games::<TicTacToe, _, _, _>(
            &arena::RandomPlayer,
            &perfect,
            &*ORACLE,
            100,
            0,
        );
        assert!(games.score.fraction() < 0.9);
        assert_eq!(games.record.games(), 100);
        assert_eq!(games.record.wins, 0);
    }
}
