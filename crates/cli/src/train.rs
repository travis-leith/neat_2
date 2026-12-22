//! The training loop. `step` is a pure function of the run state. `train` adds the side effects:
//! files, terminal output, and the stop signal.

use crate::bot::{Bot, Development, genome_shape};
use crate::config::{Config, FitnessSource};
use crate::files::{Checkpoint, GenomeFile, save};
use crate::report::{OracleReport, oracle_report, oracle_score};
use arena::oracle::Score;
use arena::rng::derive_seed;
use arena::{Game, Geometry, Oracle, Task};
use neat::{GenerationReport, Genome, Population};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Tags that make independent seeds for each part of a generation.
mod tag {
    pub const COEVOLUTION: u64 = 0;
    pub const REPRODUCTION: u64 = 1;
    pub const ORACLE: u64 = 2;
    pub const INITIAL: u64 = 3;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    pub population: Population,
    pub hall_of_fame: Vec<Genome>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitnessStats {
    pub best: f64,
    pub mean: f64,
    pub median: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChampionReport {
    pub index: usize,
    pub fitness: f64,
    pub nodes: usize,
    pub connections: usize,
    pub oracle: OracleReport,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PopulationOracle {
    pub mean: f64,
    pub max: f64,
    pub legal_mean: f64,
}

/// The metrics of one generation, without the time measurements.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationResult {
    pub generation: u32,
    /// The source of the selection fitness. Anything other than coevolution is a diagnostic run.
    pub fitness_source: FitnessSource,
    pub games: usize,
    /// The number of positions scored for the supervised fitness. 0 for coevolution.
    pub positions: usize,
    pub fitness: FitnessStats,
    /// The fraction of coevolution games in which a player of the population was disqualified.
    pub disqualification_rate: f64,
    pub champion: ChampionReport,
    pub population_oracle: Option<PopulationOracle>,
    pub neat: GenerationReport,
}

pub fn initial_state<G: Geometry>(config: &Config) -> RunState {
    let (inputs, outputs) = genome_shape::<G>(&config.development());
    RunState {
        population: Population::new(
            inputs,
            outputs,
            &config.neat,
            derive_seed(config.run.seed, tag::INITIAL),
        ),
        hall_of_fame: Vec::new(),
    }
}

fn compile_all<G: Geometry>(genomes: &[Genome], development: &Development) -> Vec<Bot> {
    genomes
        .par_iter()
        .map(|g| Bot::develop::<G>(g, development))
        .collect()
}

fn fitness_stats(fitness: &[f64]) -> FitnessStats {
    let sorted: Vec<f64> =
        itertools::Itertools::sorted_by(fitness.iter().copied(), f64::total_cmp).collect();
    FitnessStats {
        best: sorted.last().copied().unwrap_or(0.0),
        mean: fitness.iter().sum::<f64>() / fitness.len() as f64,
        median: sorted[sorted.len() / 2],
    }
}

/// One generation: coevolution, oracle measures, and reproduction. Runs on the current `rayon` thread pool.
/// Returns the next state, the metrics, and the champion.
/// The selection fitness of each bot, and the coevolution scores (empty for a supervised task).
/// `task` is `Some` only for a diagnostic run.
fn fitness_of<G: Game>(
    bots: &[Bot],
    hall: &[Bot],
    config: &Config,
    task: Option<&Task<G>>,
    seed: u64,
) -> (Vec<f64>, Vec<coevo::Score>) {
    match task {
        Some(task) => (bots.par_iter().map(|b| task.score(b)).collect(), Vec::new()),
        None => {
            let scores = coevo::evaluate::<G, _>(bots, hall, &config.coevolution, seed);
            (scores.iter().map(|s| s.fitness()).collect(), scores)
        }
    }
}

pub fn step<G, O>(
    state: RunState,
    config: &Config,
    oracle: &O,
    task: Option<&Task<G>>,
) -> (RunState, GenerationResult, Genome)
where
    G: Geometry,
    O: Oracle<G> + Sync,
{
    let RunState {
        population,
        hall_of_fame,
    } = state;
    let seed = derive_seed(config.run.seed, u64::from(population.generation));
    let development = config.development();
    let bots = compile_all::<G>(&population.genomes, &development);
    let hall = compile_all::<G>(&hall_of_fame, &development);
    let (fitness, scores) = fitness_of::<G>(
        &bots,
        &hall,
        config,
        task,
        derive_seed(seed, tag::COEVOLUTION),
    );
    let champion = population.champion(&fitness);
    let oracle_seed = derive_seed(seed, tag::ORACLE);
    let champion_oracle =
        oracle_report::<G, _, _>(&bots[champion], oracle, &config.oracle, oracle_seed);
    let interval = config.oracle.population_interval;
    let population_oracle = (interval > 0 && population.generation % interval == 0).then(|| {
        let all: Vec<Score> = bots
            .par_iter()
            .map(|bot| oracle_score::<G, _, _>(bot, oracle, &config.oracle, oracle_seed))
            .collect();
        let n = all.len() as f64;
        PopulationOracle {
            mean: all.iter().map(|s| s.fraction()).sum::<f64>() / n,
            max: all.iter().map(|s| s.fraction()).fold(0.0, f64::max),
            legal_mean: all.iter().map(|s| s.legal_fraction()).sum::<f64>() / n,
        }
    });
    let games = if task.is_some() {
        0
    } else {
        2 * coevo::pairings(bots.len(), hall.len(), &config.coevolution, 0).len()
    };
    let (player_games, disqualifications) = scores.iter().fold((0u32, 0u32), |(g, d), s| {
        (g + s.record.games(), d + s.record.disqualifications)
    });
    let champion_genome = population.genomes[champion].clone();
    let generation = population.generation;
    let (next, neat_report) =
        population.next(&fitness, &config.neat, derive_seed(seed, tag::REPRODUCTION));
    let hof_interval = config.coevolution.hall_of_fame_interval.max(1);
    let insert = generation % hof_interval == 0;
    let skip = (hall_of_fame.len() + usize::from(insert))
        .saturating_sub(config.coevolution.hall_of_fame_size);
    let next_hall = hall_of_fame
        .into_iter()
        .chain(insert.then(|| champion_genome.clone()))
        .skip(skip)
        .collect();
    let result = GenerationResult {
        generation,
        fitness_source: config.run.fitness,
        positions: task.map_or(0, |t| t.cases.len() * bots.len()),
        games,
        fitness: fitness_stats(&fitness),
        disqualification_rate: f64::from(disqualifications) / f64::from(player_games.max(1)),
        champion: ChampionReport {
            index: champion,
            fitness: fitness[champion],
            nodes: champion_genome.nodes.len(),
            connections: champion_genome.enabled_connections(),
            oracle: champion_oracle,
        },
        population_oracle,
        neat: neat_report,
    };
    (
        RunState {
            population: next,
            hall_of_fame: next_hall,
        },
        result,
        champion_genome,
    )
}

/// Set by Ctrl+C. The training loop reads it between generations.
pub static STOP: AtomicBool = AtomicBool::new(false);

pub struct Context<'a, G: Game, O> {
    pub config: &'a Config,
    pub oracle: &'a O,
    /// `Some` only for a diagnostic run with a supervised fitness.
    pub task: Option<Task<G>>,
    pub pool: rayon::ThreadPool,
    pub dir: PathBuf,
    pub started: Instant,
}

#[derive(Serialize)]
struct MetricsLine<'a> {
    #[serde(flatten)]
    result: &'a GenerationResult,
    /// Seconds since the start of this process. The value starts again at 0 after a resume.
    elapsed_seconds: f64,
    seconds: f64,
    games_per_second: f64,
}

fn progress(result: &GenerationResult, seconds: f64) -> String {
    let o = &result.champion.oracle;
    format!(
        "gen {:5} | fitness best {:.3} mean {:.3} | dq {:5.1}% | oracle {:.3} legal {:.3} ({:?}) | vs perfect W{} D{} L{} DQ{} | vs random W{} D{} L{} DQ{} | species {:2} | conns {:.0} nodes {:.1} | {}",
        result.generation,
        result.fitness.best,
        result.fitness.mean,
        100.0 * result.disqualification_rate,
        o.score,
        o.legal,
        o.position_set,
        o.vs_perfect.wins,
        o.vs_perfect.draws,
        o.vs_perfect.losses,
        o.vs_perfect.disqualifications,
        o.vs_random.wins,
        o.vs_random.draws,
        o.vs_random.losses,
        o.vs_random.disqualifications,
        result.neat.species,
        result.neat.connections_mean,
        result.neat.nodes_mean,
        if result.positions > 0 {
            format!("{:.0} positions/s", result.positions as f64 / seconds)
        } else {
            format!("{:.0} games/s", result.games as f64 / seconds)
        },
    )
}

const CSV_HEADER: &str = "generation,fitness_source,elapsed_seconds,seconds,games,games_per_second,\
fitness_best,fitness_mean,fitness_median,disqualification_rate,\
champion_index,champion_fitness,champion_nodes,champion_connections,\
oracle_score,oracle_legal,oracle_position_set,oracle_all_positions,oracle_perfect_games,oracle_random_games,\
vs_perfect_wins,vs_perfect_draws,vs_perfect_losses,vs_perfect_disqualifications,\
vs_random_wins,vs_random_draws,vs_random_losses,vs_random_disqualifications,\
population_oracle_mean,population_oracle_max,population_legal_mean,\
species,nodes_mean,nodes_max,connections_mean,connections_max,recurrent_mean,recurrent_max,threshold";

/// One CSV row with the scalar metrics of a generation. A missing value is `NA`, as R expects.
fn csv_row(result: &GenerationResult, elapsed: f64, seconds: f64) -> String {
    let c = &result.champion;
    let o = &c.oracle;
    let optional = |x: Option<f64>| x.map_or_else(|| "NA".to_string(), |v| v.to_string());
    let position_set = serde_json::to_value(o.position_set)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let n = &result.neat;
    let fitness_source = serde_json::to_value(result.fitness_source)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    [
        result.generation.to_string(),
        fitness_source,
        elapsed.to_string(),
        seconds.to_string(),
        result.games.to_string(),
        (result.games as f64 / seconds).to_string(),
        result.fitness.best.to_string(),
        result.fitness.mean.to_string(),
        result.fitness.median.to_string(),
        result.disqualification_rate.to_string(),
        c.index.to_string(),
        c.fitness.to_string(),
        c.nodes.to_string(),
        c.connections.to_string(),
        o.score.to_string(),
        o.legal.to_string(),
        position_set,
        optional(o.all_positions),
        o.perfect_games.to_string(),
        o.random_games.to_string(),
        o.vs_perfect.wins.to_string(),
        o.vs_perfect.draws.to_string(),
        o.vs_perfect.losses.to_string(),
        o.vs_perfect.disqualifications.to_string(),
        o.vs_random.wins.to_string(),
        o.vs_random.draws.to_string(),
        o.vs_random.losses.to_string(),
        o.vs_random.disqualifications.to_string(),
        optional(result.population_oracle.as_ref().map(|p| p.mean)),
        optional(result.population_oracle.as_ref().map(|p| p.max)),
        optional(result.population_oracle.as_ref().map(|p| p.legal_mean)),
        n.species.to_string(),
        n.nodes_mean.to_string(),
        n.nodes_max.to_string(),
        n.connections_mean.to_string(),
        n.connections_max.to_string(),
        n.recurrent_mean.to_string(),
        n.recurrent_max.to_string(),
        n.threshold.to_string(),
    ]
    .join(",")
}

/// Appends `line` to the file at `path`. A new file gets `header` first.
fn append_lines(path: &std::path::Path, header: Option<&str>, line: &str) -> Result<(), String> {
    let new = !path.exists();
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| match (new, header) {
            (true, Some(h)) => writeln!(file, "{h}\n{line}"),
            _ => writeln!(file, "{line}"),
        })
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Writes the metrics of a generation to `metrics.jsonl` and `metrics.csv`, and the champion to `champion.json`.
fn record<G: Game>(
    ctx: &Context<'_, G, impl Sync>,
    result: &GenerationResult,
    champion: Genome,
    seconds: f64,
) -> Result<(), String> {
    let elapsed = ctx.started.elapsed().as_secs_f64();
    let line = serde_json::to_string(&MetricsLine {
        result,
        elapsed_seconds: elapsed,
        seconds,
        games_per_second: result.games as f64 / seconds,
    })
    .map_err(|e| format!("cannot encode metrics: {e}"))?;
    append_lines(&ctx.dir.join("metrics.jsonl"), None, &line)?;
    append_lines(
        &ctx.dir.join("metrics.csv"),
        Some(CSV_HEADER),
        &csv_row(result, elapsed, seconds),
    )?;
    save(
        &ctx.dir.join("champion.json"),
        &GenomeFile::new(G::NAME, ctx.config.development(), champion),
    )
}

pub fn save_checkpoint<G: Game>(
    ctx: &Context<'_, G, impl Sync>,
    state: &RunState,
) -> Result<(), String> {
    save(
        &ctx.dir.join("checkpoint.json"),
        &Checkpoint::new(G::NAME, ctx.config.clone(), state.clone()),
    )
}

fn out_of_time<G: Game>(ctx: &Context<'_, G, impl Sync>) -> bool {
    ctx.config
        .run
        .max_seconds
        .is_some_and(|limit| ctx.started.elapsed() >= Duration::from_secs(limit))
}

/// True if the last progress line is older than the progress interval.
fn progress_due<G: Game>(ctx: &Context<'_, G, impl Sync>, last: Option<Instant>) -> bool {
    last.is_none_or(|t| t.elapsed().as_secs_f64() >= ctx.config.run.progress_interval_seconds)
}

fn train_loop<G, O>(
    state: RunState,
    ctx: &Context<'_, G, O>,
    last_progress: Option<Instant>,
) -> Result<RunState, String>
where
    G: Geometry,
    O: Oracle<G> + Sync,
{
    if STOP.load(Ordering::Relaxed)
        || state.population.generation >= ctx.config.run.max_generations
        || out_of_time(ctx)
    {
        return Ok(state);
    }
    let started = Instant::now();
    let (state, result, champion) = ctx
        .pool
        .install(|| step::<G, O>(state, ctx.config, ctx.oracle, ctx.task.as_ref()));
    let seconds = started.elapsed().as_secs_f64();
    record::<G>(ctx, &result, champion, seconds)?;
    if state.population.generation % ctx.config.run.checkpoint_interval.max(1) == 0 {
        save_checkpoint::<G>(ctx, &state)?;
    }
    let reached = ctx
        .config
        .run
        .target_oracle_score
        .is_some_and(|target| result.champion.oracle.score >= target);
    let last_progress = if reached || progress_due(ctx, last_progress) {
        println!("{}", progress(&result, seconds));
        Some(Instant::now())
    } else {
        last_progress
    };
    if reached {
        println!("The champion reached the target oracle score.");
        return Ok(state);
    }
    become train_loop::<G, O>(state, ctx, last_progress)
}

/// Runs generations until a stop condition. Writes the metrics and the champion after each generation,
/// a checkpoint at the configured interval, and at most one progress line in each progress interval.
pub fn train<G, O>(state: RunState, ctx: &Context<'_, G, O>) -> Result<RunState, String>
where
    G: Geometry,
    O: Oracle<G> + Sync,
{
    train_loop::<G, O>(state, ctx, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use games::tic_tac_toe::{Oracle as TicTacToeOracle, TicTacToe};
    use std::sync::LazyLock;

    static ORACLE: LazyLock<TicTacToeOracle> = LazyLock::new(TicTacToeOracle::new);

    fn small_config(allow_recurrent: bool) -> Config {
        let base = Config::default();
        Config {
            neat: neat::NeatConfig {
                population_size: 30,
                allow_recurrent,
                add_connection_rate: 0.3,
                add_node_rate: 0.2,
                ..base.neat
            },
            coevolution: coevo::CoevoConfig {
                population_opponents: 5,
                hall_of_fame_opponents: 2,
                ..base.coevolution
            },
            oracle: crate::config::OracleConfig {
                games: 10,
                population_interval: 1,
                ..base.oracle
            },
            ..base
        }
    }

    fn run(
        state: RunState,
        config: &Config,
        threads: usize,
        generations: u32,
    ) -> (RunState, Vec<GenerationResult>) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        (0..generations).fold((state, Vec::new()), |(state, results), _| {
            let (state, result, _) =
                pool.install(|| step::<TicTacToe, _>(state, config, &*ORACLE, None));
            (
                state,
                results.into_iter().chain(std::iter::once(result)).collect(),
            )
        })
    }

    fn hyperneat_config() -> Config {
        let base = small_config(false);
        Config {
            run: crate::config::RunConfig {
                algorithm: crate::config::Algorithm::Hyperneat,
                ..base.run
            },
            neat: neat::NeatConfig {
                node_activations: vec![
                    neat::Activation::Gaussian,
                    neat::Activation::Sine,
                    neat::Activation::Tanh,
                ],
                activation_mutation_rate: 0.2,
                ..base.neat
            },
            ..base
        }
    }

    #[test]
    fn results_do_not_depend_on_the_thread_count() {
        [small_config(false), small_config(true), hyperneat_config()]
            .into_iter()
            .for_each(|config| {
                let start = initial_state::<TicTacToe>(&config);
                let one = run(start.clone(), &config, 1, 4);
                let many = run(start, &config, 4, 4);
                assert_eq!(one, many);
            });
    }

    #[test]
    fn resume_from_a_checkpoint_gives_the_same_results() {
        let config = small_config(true);
        let start = initial_state::<TicTacToe>(&config);
        let (_, straight) = run(start.clone(), &config, 2, 4);
        let (middle, first) = run(start, &config, 2, 2);
        let text = serde_json::to_string(&Checkpoint::new(TicTacToe::NAME, config.clone(), middle))
            .expect("encode");
        let loaded: Checkpoint = serde_json::from_str(&text).expect("decode");
        let (_, second) = run(loaded.state, &loaded.config, 2, 2);
        assert_eq!(
            straight,
            first.into_iter().chain(second).collect::<Vec<_>>()
        );
    }

    #[test]
    fn configuration_file_documents_the_defaults() {
        let text = include_str!("../../../configs/tic_tac_toe.toml");
        let config: Config = toml::from_str(text).expect("the file is valid");
        assert_eq!(config, Config::default());
    }

    #[test]
    fn supervised_fitness_is_the_task_score_and_plays_no_games() {
        let config = Config {
            run: crate::config::RunConfig {
                fitness: FitnessSource::Tactics,
                ..small_config(false).run
            },
            ..small_config(false)
        };
        let task = games::tic_tac_toe::tactics_task(&ORACLE);
        let state = initial_state::<TicTacToe>(&config);
        let best = state
            .population
            .genomes
            .iter()
            .map(|g| task.score(&Bot::develop::<TicTacToe>(g, &config.development())))
            .fold(0.0, f64::max);
        let (_, result, _) = step::<TicTacToe, _>(state, &config, &*ORACLE, Some(&task));
        assert_eq!(result.games, 0);
        assert_eq!(result.fitness.best, best);
        assert_eq!(result.fitness_source, FitnessSource::Tactics);
    }

    #[test]
    fn csv_row_has_one_value_for_each_column() {
        let config = small_config(false);
        let (_, results) = run(initial_state::<TicTacToe>(&config), &config, 1, 1);
        let row = csv_row(&results[0], 1.0, 0.5);
        assert_eq!(row.split(',').count(), CSV_HEADER.split(',').count());
    }
}
