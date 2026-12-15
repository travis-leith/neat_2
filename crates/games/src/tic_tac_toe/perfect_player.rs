use super::{Oracle, Position, TicTacToe, cells};
use arena::Player;
use arena::rng::below;

/// Selects a perfect move from the oracle, uniformly at random between equal perfect moves.
pub struct PerfectPlayer<'a> {
    oracle: &'a Oracle,
}

impl<'a> PerfectPlayer<'a> {
    pub fn new(oracle: &'a Oracle) -> Self {
        Self { oracle }
    }
}

impl Player<TicTacToe> for PerfectPlayer<'_> {
    type State = u64;

    fn new_state(&self, seed: u64) -> u64 {
        seed
    }

    fn select_move(&self, position: Position, state: u64) -> (u8, u64) {
        let perfect = self
            .oracle
            .entry(position)
            .expect("the match runner asks for a move only in a position that is not terminal")
            .perfect;
        let choice = below(state, u64::from(perfect.count_ones())) as usize;
        let mv = cells(perfect)
            .nth(choice)
            .expect("choice is less than the number of perfect moves");
        (mv, state.wrapping_add(1))
    }
}

#[cfg(test)]
mod tests {
    use super::super::oracle::tests::ORACLE;
    use super::*;
    use arena::{GameEnd, RandomPlayer, Side, play_game};

    const GAMES: u64 = 2_000;

    #[test]
    fn perfect_player_never_loses_against_random_player() {
        let perfect = PerfectPlayer::new(&ORACLE);
        (0..GAMES).for_each(|seed| {
            let (_, as_first) = play_game::<TicTacToe, _, _>(&perfect, &RandomPlayer, seed);
            let (_, as_second) = play_game::<TicTacToe, _, _>(&RandomPlayer, &perfect, seed);
            assert_ne!(as_first.winner(), Some(Side::Second), "seed {seed}");
            assert_ne!(as_second.winner(), Some(Side::First), "seed {seed}");
        });
    }

    #[test]
    fn perfect_player_draws_against_itself() {
        let perfect = PerfectPlayer::new(&ORACLE);
        (0..GAMES).for_each(|seed| {
            let (_, end) = play_game::<TicTacToe, _, _>(&perfect, &perfect, seed);
            assert_eq!(end, GameEnd::Draw, "seed {seed}");
        });
    }

    #[test]
    fn perfect_player_varies_between_equal_moves() {
        let perfect = PerfectPlayer::new(&ORACLE);
        let first_moves: std::collections::HashSet<u8> = (0..100)
            .map(|seed| perfect.select_move(Position::EMPTY, seed).0)
            .collect();
        assert_eq!(first_moves.len(), 9);
    }
}
