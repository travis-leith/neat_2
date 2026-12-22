//! Saved files. Each file has a kind, a format version, and the game name.

use crate::bot::Development;
use crate::config::Config;
use crate::train::RunState;
use neat::Genome;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenomeFile {
    pub kind: String,
    pub version: u32,
    pub game: String,
    pub development: Development,
    pub genome: Genome,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub kind: String,
    pub version: u32,
    pub game: String,
    pub config: Config,
    pub state: RunState,
}

impl GenomeFile {
    pub fn new(game: &str, development: Development, genome: Genome) -> Self {
        Self {
            kind: "genome".to_string(),
            version: VERSION,
            game: game.to_string(),
            development,
            genome,
        }
    }
}

impl Checkpoint {
    pub fn new(game: &str, config: Config, state: RunState) -> Self {
        Self {
            kind: "checkpoint".to_string(),
            version: VERSION,
            game: game.to_string(),
            config,
            state,
        }
    }
}

/// Writes to a temporary file first, so that a stop during the write does not damage the old file.
pub fn save<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, text)
        .map_err(|e| format!("cannot write {}: {e}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn load<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("cannot decode {}: {e}", path.display()))
}

fn check(
    path: &Path,
    kind: &str,
    version: u32,
    game: &str,
    want_kind: &str,
    want_game: &str,
) -> Result<(), String> {
    match (kind == want_kind, version == VERSION, game == want_game) {
        (false, _, _) => Err(format!(
            "{} is a {kind} file, not a {want_kind} file",
            path.display()
        )),
        (_, false, _) => Err(format!(
            "{} has format version {version}, not {VERSION}",
            path.display()
        )),
        (_, _, false) => Err(format!(
            "{} is for the game {game}, not {want_game}",
            path.display()
        )),
        _ => Ok(()),
    }
}

pub fn load_genome(path: &Path, game: &str) -> Result<GenomeFile, String> {
    let file: GenomeFile = load(path)?;
    check(path, &file.kind, file.version, &file.game, "genome", game).map(|()| file)
}

pub fn load_checkpoint(path: &Path, game: &str) -> Result<Checkpoint, String> {
    let file: Checkpoint = load(path)?;
    check(
        path,
        &file.kind,
        file.version,
        &file.game,
        "checkpoint",
        game,
    )
    .map(|()| file)
}
