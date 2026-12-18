//! Competitive coevolution: rewarded fitness from games between evolved players.

use arena::rng::{below, derive_seed};
use arena::{Game, GameEnd, Player, Record, Side, play_from, random_opening};
use itertools::Itertools;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Points for each way a game can end, and for each legal move. Points must not be negative.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Points {
    pub win: f64,
    pub draw: f64,
    pub loss: f64,
    pub win_by_disqualification: f64,
    pub loss_by_disqualification: f64,
    /// Points for each legal move in a lost game (a loss or a disqualification). A won or drawn game
    /// always gets the maximum: `legal_move` times the maximum number of moves of one side.
    /// Thus a longer game never gives more points than a win.
    pub legal_move: f64,
    /// Extra points for a win (not a win by disqualification) for each of its own moves fewer than the
    /// maximum. A faster win gets more points, so a player gets a reward when it takes a win at once.
    pub win_speed: f64,
}

impl Default for Points {
    fn default() -> Self {
        Self {
            win: 1.0,
            draw: 0.5,
            loss: 0.2,
            win_by_disqualification: 1.0,
            loss_by_disqualification: 0.0,
            legal_move: 0.03,
            win_speed: 0.0,
        }
    }
}

impl Points {
    /// The points of the player on `side`, who made `legal_moves` legal moves. `max_moves` is the
    /// maximum number of moves of one side in one game.
    pub fn of(&self, end: GameEnd, side: Side, legal_moves: u32, max_moves: u32) -> f64 {
        let full = self.legal_move * f64::from(max_moves);
        let partial = self.legal_move * f64::from(legal_moves.min(max_moves));
        match end {
            GameEnd::Draw => self.draw + full,
            GameEnd::Win(winner) if winner == side => {
                let saved = f64::from(max_moves - legal_moves.min(max_moves));
                self.win + full + self.win_speed * saved
            }
            GameEnd::Disqualified(loser) if loser != side => self.win_by_disqualification + full,
            GameEnd::Win(_) => self.loss + partial,
            GameEnd::Disqualified(_) => self.loss_by_disqualification + partial,
        }
    }

    /// Checks that all points are not negative, and that the order win > draw > loss > loss by
    /// disqualification stays true for all game lengths. A win by disqualification must also be
    /// worth more than a draw. `win_speed` only adds to a win, so it cannot break the order.
    pub fn check(&self, max_moves: u32) -> Result<(), String> {
        let bonus = self.legal_move * f64::from(max_moves);
        let values = [
            self.win,
            self.draw,
            self.loss,
            self.win_by_disqualification,
            self.loss_by_disqualification,
            self.legal_move,
            self.win_speed,
        ];
        match () {
            () if values.iter().any(|&v| v < 0.0 || !v.is_finite()) => {
                Err("points must not be negative".to_string())
            }
            () if self.win <= self.draw || self.win_by_disqualification <= self.draw => {
                Err("win and win_by_disqualification must be more than draw".to_string())
            }
            () if self.draw <= self.loss + bonus => Err(format!(
                "draw must be more than loss + legal_move * {max_moves} (the largest possible legal-move points)"
            )),
            () if self.loss <= self.loss_by_disqualification + bonus => Err(format!(
                "loss must be more than loss_by_disqualification + legal_move * {max_moves}"
            )),
            () => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CoevoConfig {
    /// Opponents that each genome selects from the population. A value of at least
    /// `population_size - 1` gives a full round robin.
    pub population_opponents: usize,
    /// Opponents that each genome selects from the hall of fame.
    pub hall_of_fame_opponents: usize,
    /// The maximum number of genomes in the hall of fame. The oldest genome leaves first.
    pub hall_of_fame_size: usize,
    /// The champion goes into the hall of fame after each N generations. A larger value spreads the
    /// hall of fame over more of the history of the run.
    pub hall_of_fame_interval: u32,
    /// The number of uniformly random legal moves at the start of each pairing is uniform in
    /// `opening_plies_min..=opening_plies_max`. Both games of a pairing start from the same opening, with
    /// the sides exchanged. The bots stay deterministic, but they meet more positions. The opening moves
    /// get no legal-move points.
    pub opening_plies_min: u32,
    pub opening_plies_max: u32,
    pub points: Points,
}

impl Default for CoevoConfig {
    fn default() -> Self {
        Self {
            population_opponents: 30,
            hall_of_fame_opponents: 5,
            hall_of_fame_size: 50,
            hall_of_fame_interval: 10,
            opening_plies_min: 5,
            opening_plies_max: 5,
            points: Points::default(),
        }
    }
}

impl CoevoConfig {
    /// Checks the points (see `Points::check`) and the opening lengths.
    pub fn check(&self, max_moves: u32) -> Result<(), String> {
        if self.opening_plies_min > self.opening_plies_max {
            return Err("opening_plies_min must not be more than opening_plies_max".to_string());
        }
        self.points
            .check(max_moves)
            .map_err(|e| format!("points: {e}"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opponent {
    Population(usize),
    HallOfFame(usize),
}

/// Two games: the player moves first in the first game, and the opponent in the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairing {
    pub player: usize,
    pub opponent: Opponent,
}

/// The coevolution result of one genome.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Score {
    pub points: f64,
    pub record: Record,
}

impl Score {
    /// The rewarded fitness: the mean points for each game.
    pub fn fitness(self) -> f64 {
        match self.record.games() {
            0 => 0.0,
            games => self.points / f64::from(games),
        }
    }

    fn with(self, points: f64, end: GameEnd, side: Side) -> Self {
        Self {
            points: self.points + points,
            record: self.record.with(end, side),
        }
    }
}

/// `count` items of `available`, selected at random without repetition.
fn sample(count: usize, available: impl Iterator<Item = usize>, seed: u64) -> Vec<usize> {
    available
        .map(|j| (derive_seed(seed, j as u64), j))
        .k_smallest(count)
        .map(|(_, j)| j)
        .collect()
}

/// All pairings of a generation, in a fixed order.
pub fn pairings(
    population: usize,
    hall_of_fame: usize,
    config: &CoevoConfig,
    seed: u64,
) -> Vec<Pairing> {
    (0..population)
        .flat_map(|i| {
            let s = derive_seed(seed, i as u64);
            let from_population = sample(
                config.population_opponents,
                (0..population).filter(move |&j| j != i),
                derive_seed(s, 0),
            )
            .into_iter()
            .map(Opponent::Population);
            let from_hall = sample(
                config.hall_of_fame_opponents,
                0..hall_of_fame,
                derive_seed(s, 1),
            )
            .into_iter()
            .map(Opponent::HallOfFame);
            from_population
                .chain(from_hall)
                .map(move |opponent| Pairing {
                    player: i,
                    opponent,
                })
        })
        .collect()
}

/// The end of one game, and the legal moves of the first and the second side.
#[derive(Clone, Copy, Debug)]
pub struct Finished {
    end: GameEnd,
    moves: [u32; 2],
}

impl Finished {
    const fn moves_of(self, side: Side) -> u32 {
        match side {
            Side::First => self.moves[0],
            Side::Second => self.moves[1],
        }
    }
}

fn play_pairing<G, P>(
    population: &[P],
    hall_of_fame: &[P],
    pairing: Pairing,
    openings: (u32, u32),
    seed: u64,
    states: (P::State, P::State),
) -> ((Finished, Finished), (P::State, P::State))
where
    G: Game,
    P: Player<G>,
{
    let player = &population[pairing.player];
    let opponent = match pairing.opponent {
        Opponent::Population(j) => &population[j],
        Opponent::HallOfFame(h) => &hall_of_fame[h],
    };
    let (mine, theirs) = states;
    let (min, max) = openings;
    let plies = min + below(derive_seed(seed, 3), u64::from(max - min) + 1) as u32;
    let start = random_opening::<G>(plies, derive_seed(seed, 2));
    let first = play_from::<G, _, _>(player, opponent, start, derive_seed(seed, 0), mine, theirs);
    let first_game = Finished {
        end: first.end,
        moves: [
            first.legal_moves(Side::First),
            first.legal_moves(Side::Second),
        ],
    };
    let second = play_from::<G, _, _>(
        opponent,
        player,
        start,
        derive_seed(seed, 1),
        first.second_state,
        first.first_state,
    );
    let second_game = Finished {
        end: second.end,
        moves: [
            second.legal_moves(Side::First),
            second.legal_moves(Side::Second),
        ],
    };
    (
        (first_game, second_game),
        (second.second_state, second.first_state),
    )
}

/// The scores of all genomes, in one pass over the pairings. A genome gets points from its own pairings,
/// and from pairings in which another genome of the population selected it. Hall-of-fame genomes get no points.
fn scores(
    population: usize,
    pairings: &[Pairing],
    ends: &[(Finished, Finished)],
    points: &Points,
    max_moves: u32,
) -> Vec<Score> {
    let results: HashMap<usize, Vec<(Finished, Side)>> = pairings
        .iter()
        .zip(ends)
        .flat_map(|(pairing, &(first, second))| {
            let mine = [
                (pairing.player, (first, Side::First)),
                (pairing.player, (second, Side::Second)),
            ];
            let theirs = match pairing.opponent {
                Opponent::Population(j) => {
                    vec![(j, (first, Side::Second)), (j, (second, Side::First))]
                }
                Opponent::HallOfFame(_) => Vec::new(),
            };
            mine.into_iter().chain(theirs)
        })
        .into_group_map();
    (0..population)
        .map(|g| {
            results.get(&g).map_or(Score::default(), |games| {
                games.iter().fold(Score::default(), |score, &(game, side)| {
                    let earned = points.of(game.end, side, game.moves_of(side), max_moves);
                    score.with(earned, game.end, side)
                })
            })
        })
        .collect()
}

/// Plays all pairings of a generation on the current `rayon` thread pool.
/// The result is the same for all thread counts.
pub fn evaluate<G, P>(
    population: &[P],
    hall_of_fame: &[P],
    config: &CoevoConfig,
    seed: u64,
) -> Vec<Score>
where
    G: Game,
    P: Player<G> + Sync,
    P::State: Send,
{
    let pairings = pairings(
        population.len(),
        hall_of_fame.len(),
        config,
        derive_seed(seed, 0),
    );
    let game_seed = derive_seed(seed, 1);
    let ends: Vec<(Finished, Finished)> = pairings
        .par_iter()
        .enumerate()
        .map_init(
            || (P::State::default(), P::State::default()),
            |states, (k, &pairing)| {
                // Performance exception: each thread reuses its player states, so that game play does not allocate (NFR-P2).
                let (ends, reused) = play_pairing::<G, P>(
                    population,
                    hall_of_fame,
                    pairing,
                    (config.opening_plies_min, config.opening_plies_max),
                    derive_seed(game_seed, k as u64),
                    std::mem::take(states),
                );
                *states = reused;
                ends
            },
        )
        .collect();
    scores(
        population.len(),
        &pairings,
        &ends,
        &config.points,
        G::MAX_SIDE_MOVES,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairings_have_distinct_opponents_and_no_self_play() {
        let config = CoevoConfig {
            population_opponents: 4,
            hall_of_fame_opponents: 2,
            ..CoevoConfig::default()
        };
        let all = pairings(10, 3, &config, 7);
        assert_eq!(all.len(), 10 * 6);
        (0..10).for_each(|i| {
            let mine: Vec<Opponent> = all
                .iter()
                .filter(|p| p.player == i)
                .map(|p| p.opponent)
                .collect();
            let distinct: std::collections::HashSet<_> =
                mine.iter().map(|o| format!("{o:?}")).collect();
            assert_eq!(distinct.len(), 6);
            assert!(!mine.contains(&Opponent::Population(i)));
        });
    }

    #[test]
    fn large_opponent_count_gives_a_round_robin() {
        let config = CoevoConfig {
            population_opponents: 100,
            hall_of_fame_opponents: 100,
            ..CoevoConfig::default()
        };
        assert_eq!(pairings(5, 2, &config, 0).len(), 5 * (4 + 2));
    }

    #[test]
    fn points_follow_the_end_the_side_and_the_legal_moves() {
        let p = Points {
            legal_move: 0.01,
            win_speed: 0.0,
            ..Points::default()
        };
        let full = 0.05;
        assert_eq!(
            p.of(GameEnd::Win(Side::First), Side::First, 3, 5),
            p.win + full
        );
        assert_eq!(
            p.of(GameEnd::Win(Side::First), Side::Second, 2, 5),
            p.loss + 0.02
        );
        assert_eq!(
            p.of(GameEnd::Disqualified(Side::First), Side::First, 1, 5),
            p.loss_by_disqualification + 0.01
        );
        assert_eq!(
            p.of(GameEnd::Disqualified(Side::First), Side::Second, 0, 5),
            p.win_by_disqualification + full
        );
        assert_eq!(p.of(GameEnd::Draw, Side::Second, 4, 5), p.draw + full);
    }

    #[test]
    fn a_faster_win_gets_more_points() {
        let p = Points::default();
        let fast = p.of(GameEnd::Win(Side::First), Side::First, 3, 5);
        let slow = p.of(GameEnd::Win(Side::First), Side::First, 5, 5);
        assert!((fast - slow - 2.0 * p.win_speed).abs() < 1e-12);
        let by_disqualification = p.of(GameEnd::Disqualified(Side::Second), Side::First, 3, 5);
        assert_eq!(
            by_disqualification,
            p.win_by_disqualification + p.legal_move * 5.0
        );
    }

    #[test]
    fn a_win_is_worth_more_than_any_other_game_of_any_length() {
        let p = Points::default();
        assert_eq!(p.check(5), Ok(()));
        let shortest_win = p.of(GameEnd::Win(Side::First), Side::First, 0, 5);
        let best_draw = p.of(GameEnd::Draw, Side::First, 5, 5);
        let longest_loss = p.of(GameEnd::Win(Side::Second), Side::First, 5, 5);
        let longest_dq = p.of(GameEnd::Disqualified(Side::First), Side::First, 5, 5);
        let shortest_loss = p.of(GameEnd::Win(Side::Second), Side::First, 0, 5);
        assert!(shortest_win > best_draw && best_draw > longest_loss && shortest_loss > longest_dq);
    }

    #[test]
    fn check_rejects_points_that_break_the_order() {
        let too_large = Points {
            legal_move: 0.1,
            ..Points::default()
        };
        assert!(too_large.check(5).is_err());
        let negative = Points {
            loss: -1.0,
            ..Points::default()
        };
        assert!(negative.check(5).is_err());
    }
}
