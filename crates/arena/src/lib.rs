#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

//! Generic game, player, and match types for two-player, turn-based games.

pub mod game;
pub mod matches;
pub mod player;
pub mod rng;

pub use game::{Game, Outcome, Side};
pub use matches::{GameEnd, play_game};
pub use player::{Player, RandomPlayer};
