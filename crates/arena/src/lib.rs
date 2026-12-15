#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

//! Generic game, player, match, and oracle types for two-player, turn-based games.

pub mod game;
pub mod matches;
pub mod oracle;
pub mod player;
pub mod rng;

pub use game::{Game, Outcome, Side};
pub use matches::{GameEnd, Record, play_game, play_game_with};
pub use oracle::{Oracle, PerfectPlayer};
pub use player::{Player, RandomPlayer};
