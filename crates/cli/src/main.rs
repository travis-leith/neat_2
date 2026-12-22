#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

mod bot;
mod config;
mod files;
mod report;
mod train;
mod tui;

use arena::{Game, RandomPlayer};
use bot::Bot;
use clap::{Parser, Subcommand, ValueEnum};
use config::{Config, FitnessSource};
use games::tic_tac_toe::{Oracle, TicTacToe, tactics_task};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tui::First;

#[derive(Parser)]
#[command(about = "Evolutionary algorithms for two-player games")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evolve tic-tac-toe players with NEAT and competitive coevolution.
    Train {
        /// A TOML configuration file. Missing parameters get their default values. With --resume, the run
        /// continues from the checkpoint with this configuration. If run.name and run.output_dir give the
        /// directory of the checkpoint, the run continues in that directory. Otherwise it is a new branch.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Continue a run from its checkpoint file.
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Replaces `run.max_generations` of the configuration.
        #[arg(long)]
        max_generations: Option<u32>,
    },
    /// Show the oracle measures of a saved genome.
    Eval {
        genome: PathBuf,
        /// Games against each reference player.
        #[arg(long, default_value_t = 1000)]
        games: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Play tic-tac-toe in the terminal.
    Play {
        /// A saved genome to play against. If it is not given, the opponent is a reference player.
        #[arg(long)]
        genome: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Opponent::Perfect, conflicts_with = "genome")]
        opponent: Opponent,
        /// The side that moves first in each game.
        #[arg(long, value_enum, default_value_t = First::Random)]
        first: First,
        /// The source of all random numbers in the session.
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Show the structure of a saved genome.
    Inspect { genome: PathBuf },
}

#[derive(Clone, Copy, ValueEnum)]
enum Opponent {
    Perfect,
    Random,
}

fn read_config(path: Option<&Path>) -> Result<Config, String> {
    path.map_or(Ok(Config::default()), |path| {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        toml::from_str(&text).map_err(|e| format!("cannot decode {}: {e}", path.display()))
    })
}

/// Makes the run directory of `config` and writes the configuration into it. The directory must not be in use.
fn new_run_dir(config: &Config) -> Result<PathBuf, String> {
    let dir = config.run.output_dir.join(&config.run.name);
    if dir.join("checkpoint.json").exists() || dir.join("metrics.jsonl").exists() {
        return Err(format!(
            "the run directory {} is in use. Use --resume or change run.name",
            dir.display()
        ));
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let text =
        toml::to_string(&config).map_err(|e| format!("cannot encode the configuration: {e}"))?;
    std::fs::write(dir.join("config.toml"), text)
        .map_err(|e| format!("cannot write the configuration: {e}"))?;
    Ok(dir)
}

fn start_run(config: Option<&Path>) -> Result<(Config, train::RunState, PathBuf), String> {
    let config = read_config(config)?;
    let dir = new_run_dir(&config)?;
    let state = train::initial_state::<TicTacToe>(&config);
    Ok((config, state, dir))
}

fn checkpoint_dir(path: &Path) -> PathBuf {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn same_dir(a: &Path, b: &Path) -> bool {
    matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(a), Ok(b)) if a == b)
}

/// Continues from a checkpoint with a new configuration. If the configuration names the run directory of
/// the checkpoint, the run continues in that directory with the new settings. Otherwise the run continues
/// as a branch in the run directory of the configuration.
/// The random numbers come from the new seed and the generation number.
fn branch_run(path: &Path, config: &Path) -> Result<(Config, train::RunState, PathBuf), String> {
    let checkpoint = files::load_checkpoint(path, TicTacToe::NAME)?;
    let config = read_config(Some(config))?;
    let old_dir = checkpoint_dir(path);
    let in_place = same_dir(&config.run.output_dir.join(&config.run.name), &old_dir);
    let dir = if in_place {
        let text = toml::to_string(&config)
            .map_err(|e| format!("cannot encode the configuration: {e}"))?;
        std::fs::write(old_dir.join("config.toml"), text)
            .map_err(|e| format!("cannot write the configuration: {e}"))?;
        old_dir
    } else {
        new_run_dir(&config)?
    };
    println!(
        "Continuing from generation {} of {} with a new configuration{}.",
        checkpoint.state.population.generation,
        path.display(),
        if in_place {
            ", in the same run directory"
        } else {
            ", as a branch"
        }
    );
    Ok((config, checkpoint.state, dir))
}

fn resume_run(path: &Path) -> Result<(Config, train::RunState, PathBuf), String> {
    let checkpoint = files::load_checkpoint(path, TicTacToe::NAME)?;
    let dir = checkpoint_dir(path);
    println!(
        "Continuing from generation {}.",
        checkpoint.state.population.generation
    );
    Ok((checkpoint.config, checkpoint.state, dir))
}

fn run_train(
    config: Option<PathBuf>,
    resume: Option<PathBuf>,
    max_generations: Option<u32>,
) -> Result<(), String> {
    let (config, state, dir) = match (&resume, &config) {
        (Some(path), Some(config)) => branch_run(path, config)?,
        (Some(path), None) => resume_run(path)?,
        (None, _) => start_run(config.as_deref())?,
    };
    let config = Config {
        run: config::RunConfig {
            max_generations: max_generations.unwrap_or(config.run.max_generations),
            ..config.run
        },
        ..config
    };
    if config.run.algorithm == config::Algorithm::Hyperneat && config.neat.allow_recurrent {
        return Err(
            "HyperNEAT needs a feed-forward CPPN: set neat.allow_recurrent = false".to_string(),
        );
    }
    config
        .coevolution
        .check(TicTacToe::MAX_SIDE_MOVES)
        .map_err(|e| format!("invalid coevolution settings: {e}"))?;
    ctrlc::set_handler(|| {
        println!("\nStopping after this generation.");
        train::STOP.store(true, std::sync::atomic::Ordering::Relaxed);
    })
    .map_err(|e| format!("cannot set the Ctrl+C handler: {e}"))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.run.threads)
        .build()
        .map_err(|e| format!("cannot make the thread pool: {e}"))?;
    println!(
        "Run directory: {}. Threads: {}.",
        dir.display(),
        pool.current_num_threads()
    );
    let oracle = Oracle::new();
    let task = match config.run.fitness {
        FitnessSource::Coevolution => None,
        FitnessSource::Tactics => Some(tactics_task(&oracle)),
        FitnessSource::Oracle => Some(arena::Task::from_oracle(&oracle)),
    };
    if let Some(task) = &task {
        println!(
            "Diagnostic run: the fitness is {:?} on {} positions, not coevolution.",
            config.run.fitness,
            task.cases.len()
        );
    }
    let ctx = train::Context {
        config: &config,
        oracle: &oracle,
        task,
        pool,
        dir,
        started: Instant::now(),
    };
    let state = train::train::<TicTacToe, _>(state, &ctx)?;
    train::save_checkpoint::<TicTacToe>(&ctx, &state)?;
    println!(
        "Stopped at generation {}. The checkpoint and the champion are in {}.",
        state.population.generation,
        ctx.dir.display()
    );
    Ok(())
}

fn run_eval(path: &Path, games: u32, seed: u64) -> Result<(), String> {
    let file = files::load_genome(path, TicTacToe::NAME)?;
    let bot = Bot::develop::<TicTacToe>(&file.genome, &file.development);
    let oracle = Oracle::new();
    let config = config::OracleConfig {
        games,
        ..config::OracleConfig::default()
    };
    let r = report::oracle_report::<TicTacToe, _, _>(&bot, &oracle, &config, seed);
    let record = |name: &str, x: arena::Record| {
        println!(
            "vs {name:7}: {} wins, {} draws, {} losses, {} disqualifications",
            x.wins, x.draws, x.losses, x.disqualifications
        )
    };
    println!("oracle score ({:?}): {:.4}", r.position_set, r.score);
    match r.all_positions {
        Some(score) => println!("all positions:        {score:.4}"),
        None => println!("all positions:        not available (stateful player)"),
    }
    println!("perfect-player games: {:.4}", r.perfect_games);
    println!("random-player games:  {:.4}", r.random_games);
    record("perfect", r.vs_perfect);
    record("random", r.vs_random);
    Ok(())
}

fn run_inspect(path: &Path) -> Result<(), String> {
    let file = files::load_genome(path, TicTacToe::NAME)?;
    let g = &file.genome;
    println!(
        "hidden activation: {:?}. output activation: {:?}. development: {:?}.",
        g.activation, g.output_activation, file.development
    );
    println!("nodes ({}):", g.nodes.len());
    g.nodes.iter().for_each(|n| match n.activation {
        Some(a) => println!("  {:4} {:?} ({a:?})", n.id, n.kind),
        None => println!("  {:4} {:?}", n.id, n.kind),
    });
    println!(
        "connections ({} enabled of {}):",
        g.enabled_connections(),
        g.connections.len()
    );
    println!("  innov  source -> target    weight  enabled  recurrent");
    g.connections.iter().for_each(|c| {
        println!(
            "  {:5}  {:6} -> {:6}  {:8.3}  {:7}  {:9}",
            c.innovation, c.source, c.target, c.weight, c.enabled, c.recurrent
        )
    });
    Ok(())
}

fn run_play(
    genome: Option<PathBuf>,
    opponent: Opponent,
    first: First,
    seed: u64,
) -> Result<(), String> {
    match (genome, opponent) {
        (Some(path), _) => {
            let file = files::load_genome(&path, TicTacToe::NAME)?;
            tui::run::<TicTacToe, _>(
                &Bot::develop::<TicTacToe>(&file.genome, &file.development),
                first,
                seed,
            );
        }
        (None, Opponent::Perfect) => {
            let oracle = Oracle::new();
            tui::run::<TicTacToe, _>(&arena::PerfectPlayer::new(&oracle), first, seed);
        }
        (None, Opponent::Random) => tui::run::<TicTacToe, _>(&RandomPlayer, first, seed),
    }
    Ok(())
}

fn main() {
    let result = match Cli::parse().command {
        Command::Train {
            config,
            resume,
            max_generations,
        } => run_train(config, resume, max_generations),
        Command::Eval {
            genome,
            games,
            seed,
        } => run_eval(&genome, games, seed),
        Command::Play {
            genome,
            opponent,
            first,
            seed,
        } => run_play(genome, opponent, first, seed),
        Command::Inspect { genome } => run_inspect(&genome),
    };
    if let Err(message) = result {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
