#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

//! Generic game, player, match, and oracle types for two-player, turn-based games.

pub mod game;
pub mod matches;
pub mod oracle;
pub mod player;
pub mod rng;
pub mod task;

pub use game::{Game, Geometry, Outcome, Side};
pub use matches::{GameEnd, Played, Record, play_from, play_game, play_game_with, random_opening};
pub use oracle::{Oracle, PerfectPlayer};
pub use player::{Player, RandomPlayer};
pub use task::Task;
