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
use cozy_chess::{Board, GameStatus};
use std::{
    fs,
    io::{self, Write},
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
        let mut games = match fs::read(path).and_then(|bytes| read_games(&bytes)) {
            Ok(games) => games,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                eprintln!("[Warning] starting new games, could not use {}: {e}", path.display());
                Vec::new()
            }
        };
        games.resize_with(slots, Default::default);
        let (bytes, positions): (Vec<_>, Vec<_>) = games.into_iter().unzip();
        let store = UnfinishedGames {
            path: path.to_owned(),
            slots: bytes.into_iter().map(Mutex::new).collect(),
            saving: Mutex::new(()),
        };
        (store, positions)
    }

    /// Adds the position just played in generator `id`'s game.
    pub fn record(&self, id: usize, position: &Position) {
        write_position(&mut lock(&self.slots[id]), position);
    }

    /// Forgets generator `id`'s game, once it has been handed over as finished.
    pub fn clear(&self, id: usize) {
        lock(&self.slots[id]).clear();
    }

    /// Writes all games in progress and returns how many. The file is replaced in one step, so a
    /// crash while writing leaves the previous one.
    pub fn save(&self) -> io::Result<usize> {
        let _one_at_a_time = lock(&self.saving);
        let mut bytes = MAGIC.to_vec();
        bytes.extend((self.slots.len() as u32).to_le_bytes());
        let mut games = 0;
        for slot in &self.slots {
            let game = lock(slot);
            games += !game.is_empty() as usize;
            bytes.extend((game.len() as u32).to_le_bytes());
            bytes.extend(&*game);
        }
        if games == 0 && !self.path.exists() {
            return Ok(0);
        }
        if let Some(folder) = self.path.parent() {
            fs::create_dir_all(folder)?;
        }
        let temporary = self.path.with_extension("tmp");
        let mut file = fs::File::create(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, &self.path)?;
        Ok(games)
    }
}

/// One position: move (from, to, promotion or 255), search visits, full search or not, then the
/// search's and the network's values, each with its policy. Little-endian. The board is not stored:
/// it follows from the moves.
fn write_position(out: &mut Vec<u8>, position: &Position) {
    let mv = position.played_mv;
    out.extend([mv.from as u8, mv.to as u8, mv.promotion.map_or(255, |p| p as u8)]);
    out.extend(position.zero_visits.to_le_bytes());
    out.push(position.is_full_search as u8);
    for evaluation in [&position.zero_evaluation, &position.net_evaluation] {
        out.extend((evaluation.policy.len() as u16).to_le_bytes());
        for x in evaluation.values.to_slice().iter().chain(&evaluation.policy) {
            out.extend(x.to_le_bytes());
        }
    }
}

/// Takes `N` bytes off the front of `bytes`.
fn take<const N: usize>(bytes: &mut &[u8]) -> io::Result<[u8; N]> {
    let (head, rest) = bytes.split_first_chunk::<N>().ok_or_else(|| invalid("it is cut short"))?;
    *bytes = rest;
    Ok(*head)
}

/// Every slot's game, as stored and as positions.
fn read_games(mut bytes: &[u8]) -> io::Result<Vec<(Vec<u8>, Vec<Position>)>> {
    if &take::<8>(&mut bytes)? != MAGIC {
        return Err(invalid("it is not a file of unfinished games of this version"));
    }
    let slots = u32::from_le_bytes(take(&mut bytes)?);
    let mut games = Vec::new();
    for _ in 0..slots {
        let length = u32::from_le_bytes(take(&mut bytes)?) as usize;
        if length > bytes.len() {
            return Err(invalid("it is cut short"));
        }
        let (game, rest) = bytes.split_at(length);
        games.push((game.to_vec(), read_game(game)?));
        bytes = rest;
    }
    if !bytes.is_empty() {
        return Err(invalid("it is too long"));
    }
    Ok(games)
}

fn read_game(mut bytes: &[u8]) -> io::Result<Vec<Position>> {
    let mut board = BoardStack::new(Board::default());
    let mut positions = Vec::new();
    while !bytes.is_empty() {
        if board.status() != GameStatus::Ongoing || positions.len() >= MAX_GAME_PLIES {
            return Err(invalid("a game goes on after its end"));
        }
        let [from, to, promotion] = take(&mut bytes)?;
        let mut legal = Vec::new();
        board.board().generate_moves(|moves| {
            legal.extend(moves);
            false
        });
        let played_mv = *legal
            .iter()
            .find(|mv| {
                (mv.from as u8, mv.to as u8, mv.promotion.map_or(255, |p| p as u8))
                    == (from, to, promotion)
            })
            .ok_or_else(|| invalid("a move is not legal"))?;
        let zero_visits = u64::from_le_bytes(take(&mut bytes)?);
        let is_full_search = take::<1>(&mut bytes)? != [0];
        let zero_evaluation = read_evaluation(&mut bytes, legal.len())?;
        let net_evaluation = read_evaluation(&mut bytes, legal.len())?;
        positions.push(Position {
            board: board.clone(),
            is_full_search,
            played_mv,
            zero_visits,
            zero_evaluation,
            net_evaluation,
        });
        board.play(played_mv);
    }
    Ok(positions)
}

fn read_evaluation(bytes: &mut &[u8], legal_moves: usize) -> io::Result<ZeroEvaluationPov> {
    if u16::from_le_bytes(take(bytes)?) as usize != legal_moves {
        return Err(invalid("a policy does not match the legal moves"));
    }
    let mut float = || take(bytes).map(f32::from_le_bytes);
    let values = ZeroValuesPov {
        value: float()?,
        wdl: Wdl { w: float()?, d: float()?, l: float()? },
        moves_left: float()?,
    };
    let policy = (0..legal_moves).map(|_| float()).collect::<io::Result<_>>()?;
    Ok(ZeroEvaluationPov { values, policy })
}
