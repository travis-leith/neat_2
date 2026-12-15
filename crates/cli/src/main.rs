#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

mod tui;

use arena::RandomPlayer;
use clap::{Parser, Subcommand, ValueEnum};
use games::tic_tac_toe::{Oracle, PerfectPlayer, TicTacToe};
use tui::First;

#[derive(Parser)]
#[command(about = "Evolutionary algorithms for two-player games")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play tic-tac-toe against a reference player in the terminal.
    Play {
        #[arg(long, value_enum, default_value_t = Opponent::Perfect)]
        opponent: Opponent,
        /// The side that moves first in each game.
        #[arg(long, value_enum, default_value_t = First::Random)]
        first: First,
        /// The source of all random numbers in the session.
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Opponent {
    Perfect,
    Random,
}

fn main() {
    match Cli::parse().command {
        Command::Play {
            opponent: Opponent::Perfect,
            first,
            seed,
        } => {
            let oracle = Oracle::new();
            tui::run::<TicTacToe, _>(&PerfectPlayer::new(&oracle), first, seed);
        }
        Command::Play {
            opponent: Opponent::Random,
            first,
            seed,
        } => {
            tui::run::<TicTacToe, _>(&RandomPlayer, first, seed);
        }
    }
}
