//! A text interface for human vs bot games. It uses only the generic game interface.

use arena::rng::{below, derive_seed};
use arena::{Game, GameEnd, Player, Side, play_game};
use clap::ValueEnum;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum First {
    Human,
    Bot,
    Random,
}

const fn ordinal(side: Side) -> &'static str {
    match side {
        Side::First => "first",
        Side::Second => "second",
    }
}

fn result_text(end: GameEnd, human: Side) -> &'static str {
    match end {
        GameEnd::Draw => "The game is a draw.",
        GameEnd::Win(side) if side == human => "You win.",
        GameEnd::Win(_) => "The bot wins.",
        GameEnd::Disqualified(side) if side == human => {
            "You made an illegal move. You are disqualified."
        }
        GameEnd::Disqualified(_) => {
            "The bot made an illegal move. The bot is disqualified. You win."
        }
    }
}

/// Shows `text` and reads one line. Stops the program at the end of input.
fn prompt(text: &str) -> String {
    print!("{text}");
    io::stdout().flush().expect("standard output is writable");
    match io::stdin().lines().next() {
        Some(Ok(line)) => line,
        _ => {
            println!();
            std::process::exit(0)
        }
    }
}

fn ask_yes_no(question: &str) -> bool {
    match prompt(question).trim().to_lowercase().as_str() {
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => {
            println!("Enter y or n.");
            become ask_yes_no(question)
        }
    }
}

/// Asks until the text is a well-formed move. The match runner checks legality.
fn read_move<G: Game>() -> G::Move {
    match G::parse_move(&prompt("Your move: ")) {
        Some(mv) => mv,
        None => {
            println!("That is not a valid move. Try again.");
            become read_move::<G>()
        }
    }
}

/// The human player. Input and output are side effects at the edge of the system.
struct Human;

impl<G: Game> Player<G> for Human {
    type State = ();

    fn reset(&self, _state: (), _seed: u64) {}

    fn select_move(&self, position: G::Position, _state: ()) -> (G::Move, ()) {
        println!("\n{}\n\n{}", G::render(position), G::move_hint());
        (read_move::<G>(), ())
    }
}

fn session<G: Game, B: Player<G>>(bot: &B, first: First, seed: u64, game: u64) {
    let game_seed = derive_seed(seed, game);
    let human_side = match first {
        First::Human => Side::First,
        First::Bot => Side::Second,
        First::Random if below(derive_seed(game_seed, 2), 2) == 0 => Side::First,
        First::Random => Side::Second,
    };
    println!("\nGame {}. You move {}.", game + 1, ordinal(human_side));
    let (position, end) = match human_side {
        Side::First => play_game::<G, _, _>(&Human, bot, game_seed),
        Side::Second => play_game::<G, _, _>(bot, &Human, game_seed),
    };
    println!(
        "\n{}\n\n{}",
        G::render(position),
        result_text(end, human_side)
    );
    if ask_yes_no("Play again? [y/n] ") {
        become session::<G, B>(bot, first, seed, game + 1)
    }
}

/// Plays games until the user stops.
pub fn run<G: Game, B: Player<G>>(bot: &B, first: First, seed: u64) {
    session::<G, B>(bot, first, seed, 0)
}
