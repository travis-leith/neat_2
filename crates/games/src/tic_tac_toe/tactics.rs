//! The tactics task: the positions with an immediate win for the side to move, or with exactly one
//! immediate win for the other side, which the side to move must block. The correct moves come from the
//! rules of the game (lines), not from the minimax solution.

use super::{Oracle, Position, TicTacToe, cells, has_line};
use arena::Task;

/// The cells where `mask` gets a line with one more mark.
fn winning_cells(mask: u16, empty: u16) -> u16 {
    cells(empty)
        .filter(|&c| has_line(mask | 1 << c))
        .fold(0, |m, c| m | 1 << c)
}

/// The correct moves in `position`, or `None` if the position has no immediate tactic.
fn tactic(position: Position) -> Option<Vec<u8>> {
    let x_to_move = position.x_mask().count_ones() == position.o_mask().count_ones();
    let (own, opp) = if x_to_move {
        (position.x_mask(), position.o_mask())
    } else {
        (position.o_mask(), position.x_mask())
    };
    let empty = position.empty_mask();
    let (win, block) = (winning_cells(own, empty), winning_cells(opp, empty));
    match (win, block.count_ones()) {
        (0, 1) => Some(cells(block).collect()),
        (0, _) => None,
        _ => Some(cells(win).collect()),
    }
}

/// The tactics task over all reachable positions that are not terminal. The oracle supplies only the
/// list of reachable positions.
pub fn tactics_task(oracle: &Oracle) -> Task<TicTacToe> {
    Task {
        cases: oracle
            .entries()
            .filter_map(|(p, _)| tactic(p).map(|moves| (p, moves)))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tactic_prefers_a_win_and_needs_a_single_threat_to_block() {
        // X: 0, 1. O: 3, 4. X to move: win at 2 (O also threatens 5).
        assert_eq!(
            tactic(Position::from_masks(0b011, 0b011_000)),
            Some(vec![2])
        );
        // X: 0, 1, 8. O: 3, 4. O to move: O wins at 5.
        assert_eq!(
            tactic(Position::from_masks(0b100_000_011, 0b011_000)),
            Some(vec![5])
        );
        // X: 0, 1. O: 4. O to move: block at 2.
        assert_eq!(
            tactic(Position::from_masks(0b011, 0b010_000)),
            Some(vec![2])
        );
        // X: 4. O to move: no tactic.
        assert_eq!(tactic(Position::from_masks(0b010_000, 0)), None);
    }
}
