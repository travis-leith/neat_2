//! Competitive coevolution: rewarded fitness from games between evolved players.

use arena::rng::derive_seed;
use arena::{Game, GameEnd, Player, Record, Side, play_game_with};
use itertools::Itertools;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Points for each way a game can end. Points must not be negative.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Points {
    pub win: f64,
    pub draw: f64,
    pub loss: f64,
    pub win_by_disqualification: f64,
    pub loss_by_disqualification: f64,
}

impl Default for Points {
    fn default() -> Self {
        Self {
            win: 1.0,
            draw: 0.5,
            loss: 0.1,
            win_by_disqualification: 1.0,
            loss_by_disqualification: 0.0,
        }
    }
}

impl Points {
    /// The points of the player on `side`.
    pub fn of(&self, end: GameEnd, side: Side) -> f64 {
        match end {
            GameEnd::Draw => self.draw,
            GameEnd::Win(winner) if winner == side => self.win,
            GameEnd::Win(_) => self.loss,
            GameEnd::Disqualified(loser) if loser == side => self.loss_by_disqualification,
            GameEnd::Disqualified(_) => self.win_by_disqualification,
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
    pub points: Points,
}

impl Default for CoevoConfig {
    fn default() -> Self {
        Self {
            population_opponents: 10,
            hall_of_fame_opponents: 5,
            hall_of_fame_size: 50,
            points: Points::default(),
        }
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

fn play_pairing<G, P>(
    population: &[P],
    hall_of_fame: &[P],
    pairing: Pairing,
    seed: u64,
    states: (P::State, P::State),
) -> ((GameEnd, GameEnd), (P::State, P::State))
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
    let (_, first, mine, theirs) =
        play_game_with::<G, _, _>(player, opponent, derive_seed(seed, 0), mine, theirs);
    let (_, second, theirs, mine) =
        play_game_with::<G, _, _>(opponent, player, derive_seed(seed, 1), theirs, mine);
    ((first, second), (mine, theirs))
}

/// The scores of all genomes, in one pass over the pairings. A genome gets points from its own pairings,
/// and from pairings in which another genome of the population selected it. Hall-of-fame genomes get no points.
fn scores(
    population: usize,
    pairings: &[Pairing],
    ends: &[(GameEnd, GameEnd)],
    points: &Points,
) -> Vec<Score> {
    let results: HashMap<usize, Vec<(GameEnd, Side)>> = pairings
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
                games.iter().fold(Score::default(), |score, &(end, side)| {
                    score.with(points.of(end, side), end, side)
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
    let ends: Vec<(GameEnd, GameEnd)> = pairings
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
                    derive_seed(game_seed, k as u64),
                    std::mem::take(states),
                );
                *states = reused;
                ends
            },
        )
        .collect();
    scores(population.len(), &pairings, &ends, &config.points)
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
    fn points_follow_the_end_and_the_side() {
        let p = Points::default();
        assert_eq!(p.of(GameEnd::Win(Side::First), Side::First), p.win);
        assert_eq!(p.of(GameEnd::Win(Side::First), Side::Second), p.loss);
        assert_eq!(
            p.of(GameEnd::Disqualified(Side::First), Side::First),
            p.loss_by_disqualification
        );
        assert_eq!(
            p.of(GameEnd::Disqualified(Side::First), Side::Second),
            p.win_by_disqualification
        );
        assert_eq!(p.of(GameEnd::Draw, Side::Second), p.draw);
    }
}
