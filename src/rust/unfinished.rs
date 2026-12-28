//! Self-play games in progress, kept on disk so that stopping `main` loses none of them.
//!
//! Without this every restart starts all games at once: the long games under way are lost and the
//! first files hold mostly short games, which skews the training data.
use crate::{
    boardmanager::BoardStack,
    dataformat::{Position, ZeroEvaluationPov, ZeroValuesPov},
    mcts_trainer::Wdl,
    selfplay::MAX_GAME_PLIES,
};
use cozy_chess::{Board, GameStatus, Move, Piece, Square};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError},
};

/// Start of every file; change the number whenever the layout changes.
const MAGIC: &[u8; 8] = b"TZGAMES1";

/// Where the first game's first move is in a file: after `MAGIC`, the number of games and the
/// length of the first game.
#[cfg(test)]
pub const MOVE_OFFSET: usize = 8 + 4 + 4;

/// The games in progress, one slot per generator. A game is its positions so far; it always starts
/// from the normal starting position, as self-play does.
pub struct UnfinishedGames {
    path: PathBuf,
    slots: Vec<Mutex<Vec<u8>>>,
    saving: Mutex<()>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl UnfinishedGames {
    /// Reads the games saved in `path` for `slots` generators. Returns the store and, for each
    /// generator, the positions to carry on from (empty for a new game). A missing or unusable file
    /// means new games: it must never stop self-play.
    pub fn open(path: &Path, slots: usize) -> (Self, Vec<Vec<Position>>) {
        todo!()
    }

    /// Adds the position just played in generator `id`'s game.
    pub fn record(&self, id: usize, position: &Position) {
        todo!()
    }

    /// Forgets generator `id`'s game, once it has been handed over as finished.
    pub fn clear(&self, id: usize) {
        todo!()
    }

    /// Writes all games in progress and returns how many. The file is replaced in one step, so a
    /// crash while writing leaves the previous one.
    pub fn save(&self) -> io::Result<usize> {
        todo!()
    }
}
