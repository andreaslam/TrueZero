//! Playing one Lichess game.

use std::{
    num::NonZeroUsize,
    time::{Duration, Instant},
};

use cozy_chess::{Board, Color, Move, Piece, Square};
use futures_util::StreamExt;
use litchee::{
    api::gameplay::{
        board::{LichessBoardEvent, LichessGameFull, LichessGameState},
        challenges::LichessChallengeColor,
        games::LichessGameStatusName,
    },
    model::{LichessColor, LichessTitle},
};
use lru::LruCache;
use tokio::time::{sleep, timeout};
use tzrust::{
    boardmanager::BoardStack,
    cache::CacheEntryKey,
    dataformat::{Outcome, Position, Simulation, ZeroEvaluationAbs, ZeroEvaluationPov},
    mcts::{get_move_timed, TimeLimit},
    mcts_trainer::{EvalMode, TypeRequest},
    selfplay::CollectorMessage,
    settings::{CPUCTSettings, FPUSettings, FpuMode, MovesLeftSettings, PSTSettings, SearchSettings},
    uci::{check_castling_move_on_output, time_budget, MAX_TIMED_VISITS, MOVES_TO_GO},
};

use super::{runtime::Bot, BoxError};

const CACHE_SIZE: usize = 100_000;

/// Leaves that all games together keep in flight, at most. They are evaluated in batches of up to
/// this size. Each search gets an equal share, gathered with virtual loss
/// (`SearchSettings::batch_size`), and uses less of it while its tree is small.
pub const LEAVES_IN_FLIGHT: usize = 2048;

/// Longest search for one move, and the time for one move in a game without a clock.
const MAX_SEARCH_TIME: Duration = Duration::from_secs(30);
const NO_CLOCK_SEARCH_TIME: Duration = Duration::from_secs(10);
/// Time on our clock per move that is not search: the way to Lichess and back.
const MOVE_OVERHEAD_MS: u64 = 150;
/// A search that is still waiting for the network this long after its time gives up, so that a
/// stuck GPU does not lose the game on time.
const SEARCH_TIMEOUT_GRACE: Duration = Duration::from_secs(5);

/// Want a draw at any evaluation when our clock is this low and the opponent has at least as much.
const DRAW_LOW_TIME_MS: i64 = 10_000;
/// Otherwise want a draw when our evaluation (-1 to 1, from our point of view) is at most this.
const DRAW_MAX_VALUE: f32 = 0.0;
/// Below this time the opponent may lose on time, so a draw is worth less to us.
const OPPONENT_LOW_TIME_MS: f32 = 20_000.0;
/// How much worse than `DRAW_MAX_VALUE` we play on for that, at most.
const MAX_TIME_TOLERANCE: f32 = 0.8;
/// The increment counts as this many moves of extra time: with one, hardly anybody runs out.
const INCREMENT_MOVES: i64 = 10;

const MOVE_ATTEMPTS: u32 = 3;
const STREAM_MAX_RECONNECTS: u32 = 10;
const STREAM_RECONNECT_DELAY: Duration = Duration::from_secs(1);

struct Game<'a> {
    bot: &'a Bot,
    id: &'a str,
    us: Color,
    initial_fen: String,
    opponent: Option<String>,
    opponent_is_bot: bool,
    rated: Option<bool>,
    /// (initial seconds, increment seconds); `None` for games without a clock
    clock: Option<(u32, u32)>,
    /// Our searched positions, recorded only when collecting training data.
    positions: Vec<Position>,
    cache: LruCache<CacheEntryKey, ZeroEvaluationAbs>,
    /// Number of plies in the game when we last moved, so repeated states are not searched twice.
    moved_at_ply: Option<usize>,
}

enum Search {
    Searched {
        mv: Move,
        /// Root value from our point of view.
        value: f32,
        position: Position,
        time: Duration,
    },
    /// No search was possible or it timed out.
    Fallback(Move),
}

pub async fn run_game(bot: &Bot, id: &str, color: LichessColor) -> Result<(), BoxError> {
    let mut game = Game {
        bot,
        id,
        us: to_color(color),
        initial_fen: "startpos".into(),
        opponent: None,
        opponent_is_bot: false,
        rated: None,
        clock: None,
        positions: Vec::new(),
        cache: LruCache::new(NonZeroUsize::new(CACHE_SIZE).unwrap()),
        moved_at_ply: None,
    };

    let mut failures = 0;
    loop {
        match bot.client.bot().stream_game(id).await {
            Ok(mut events) => {
                while let Some(event) = events.next().await {
                    let state = match event {
                        Ok(LichessBoardEvent::GameFull(full)) => {
                            game.set_info(&full);
                            full.state
                        }
                        Ok(LichessBoardEvent::GameState(state)) => state,
                        Ok(_) => continue,
                        Err(error) => {
                            eprintln!("[Lichess] Game {id} stream error: {error}");
                            break;
                        }
                    };
                    failures = 0;
                    if game.on_state(&state).await? {
                        return Ok(());
                    }
                }
            }
            Err(error) => eprintln!("[Lichess] Could not open game {id} stream: {error}"),
        }
        failures += 1;
        if failures > STREAM_MAX_RECONNECTS {
            return Err(format!("game stream failed {failures} times in a row").into());
        }
        sleep(STREAM_RECONNECT_DELAY).await;
    }
}

impl Game<'_> {
    fn set_info(&mut self, full: &LichessGameFull) {
        self.initial_fen = full
            .initial_fen
            .clone()
            .unwrap_or_else(|| "startpos".into());
        let opponent = match self.us {
            Color::White => full.black.as_ref(),
            Color::Black => full.white.as_ref(),
        };
        self.opponent_is_bot =
            opponent.is_some_and(|player| player.title == Some(LichessTitle::Bot));
        // the built-in Lichess AI and anonymous players have no account to challenge (or to
        // count games against)
        self.opponent = opponent
            .filter(|player| player.ai_level.is_none() && player.id.is_some())
            .and_then(|player| player.name.clone().or_else(|| player.id.clone()));
        self.rated = full.rated;
        self.clock = full.clock.and_then(|clock| {
            let initial = clock.initial.unwrap_or(0) / 1000;
            let increment = clock.increment.unwrap_or(0).max(0) / 1000;
            (initial > 0).then_some((initial as u32, increment as u32))
        });
    }

    /// Reacts to a game state. Returns `true` once the game is over.
    async fn on_state(&mut self, state: &LichessGameState) -> Result<bool, BoxError> {
        if !matches!(
            state.status,
            LichessGameStatusName::Created | LichessGameStatusName::Started
        ) {
            self.finish(state).await;
            return Ok(true);
        }

        let start = Instant::now();
        let bs = replay(&self.initial_fen, &state.moves)?;
        let ply = state.moves.split_whitespace().count();
        if bs.board().side_to_move() != self.us || self.moved_at_ply == Some(ply) {
            return Ok(false);
        }

        let can_win = bs.board().colors(self.us).len() > 1;
        let draw_max_value = draw_max_value(state, self.us, can_win);
        let draw_offered = match self.us {
            Color::White => state.bdraw,
            Color::Black => state.wdraw,
        }
        .unwrap_or(false);

        if draw_offered && draw_max_value.is_none() && self.accept_draw().await {
            return Ok(false);
        }

        let draw_wanted = |value: f32| draw_max_value.map_or(true, |max| value <= max);

        let search = if bs.is_terminal() {
            // drawn by our rules (repetition, 50 moves), but Lichess waits for a claim
            if self.bot.client.bot().claim_draw(self.id).await.is_ok() {
                println!("[Lichess] Game {}: claimed a draw.", self.id);
                return Ok(false);
            }
            // search without the history that made the position terminal
            let bs = BoardStack::new(bs.board().clone());
            if bs.is_terminal() {
                match first_legal_move(bs.board()) {
                    Some(mv) => Search::Fallback(mv),
                    None => return Ok(false),
                }
            } else {
                self.search(&bs, state, start).await
            }
        } else {
            self.search(&bs, state, start).await
        };

        let (mv, value, mut position, effort) = match search {
            Search::Searched {
                mv,
                value,
                position,
                time,
            } => {
                if draw_offered && draw_wanted(value) && self.accept_draw().await {
                    return Ok(false);
                }
                let visits = position.zero_visits;
                let effort = format!(", {visits} visits in {:.2} s", time.as_secs_f64());
                (mv, value, Some(position), effort)
            }
            Search::Fallback(mv) => (mv, f32::NAN, None, String::new()),
        };

        let uci = check_castling_move_on_output(&bs, mv).to_string();
        let offer_draw = draw_wanted(value);
        for attempt in 1..=MOVE_ATTEMPTS {
            match self
                .bot
                .client
                .bot()
                .make_move(self.id, &uci, offer_draw)
                .await
            {
                Ok(()) => {
                    println!(
                        "[Lichess] Game {}: played {uci} (value {value:.3}{effort}{}).",
                        self.id,
                        if offer_draw { ", offering a draw" } else { "" }
                    );
                    self.moved_at_ply = Some(ply);
                    if let Some(position) = position.take().filter(|_| self.bot.collector.is_some()) {
                        self.positions.push(position);
                    }
                    return Ok(false);
                }
                Err(error) => eprintln!(
                    "[Lichess] Game {}: move {uci} failed (attempt {attempt}/{MOVE_ATTEMPTS}): {error}",
                    self.id
                ),
            }
        }
        Ok(false)
    }

    async fn accept_draw(&self) -> bool {
        match self.bot.client.bot().handle_draw(self.id, true).await {
            Ok(()) => {
                println!("[Lichess] Game {}: accepted a draw offer.", self.id);
                true
            }
            Err(error) => {
                eprintln!(
                    "[Lichess] Game {}: could not accept a draw: {error}",
                    self.id
                );
                false
            }
        }
    }

    /// Searches `bs`; our clock has been running since `start`.
    async fn search(&mut self, bs: &BoardStack, state: &LichessGameState, start: Instant) -> Search {
        let active_games = self.bot.active_games().max(1);
        let settings = search_settings(active_games, self.bot.collector.is_some());
        let (budget, grace) = search_time(state, self.us);
        let limit = TimeLimit {
            start,
            budget,
            stop_early: true,
        };
        let result = timeout(
            budget + grace,
            get_move_timed(
                bs.clone(),
                self.bot.tensor_send.clone(),
                settings,
                Some(limit),
                None,
                &mut self.cache,
            ),
        )
        .await;

        let Ok((mv, net_evaluation, _, search_evaluation, visits)) = result else {
            eprintln!(
                "[Lichess] Game {}: the network did not answer in {budget:?} (+{grace:?}); \
                 playing without a finished search.",
                self.id
            );
            return Search::Fallback(
                move_without_search(bs, &mut self.cache).expect("our turn, not terminal"),
            );
        };

        let side = bs.board().side_to_move();
        let values = search_evaluation.values.to_relative(side);
        Search::Searched {
            mv,
            time: start.elapsed(),
            value: values.value,
            position: Position {
                board: bs.clone(),
                is_full_search: true,
                played_mv: mv,
                zero_visits: visits as u64,
                zero_evaluation: ZeroEvaluationPov {
                    values,
                    policy: search_evaluation.policy,
                },
                net_evaluation: ZeroEvaluationPov {
                    values: net_evaluation.values.to_relative(side),
                    policy: net_evaluation.policy,
                },
            },
        }
    }

    async fn finish(&mut self, state: &LichessGameState) {
        // games that never really started, or whose result is unknown, are not real results
        let outcome = match state.status {
            LichessGameStatusName::Aborted
            | LichessGameStatusName::NoStart
            | LichessGameStatusName::UnknownFinish
            | LichessGameStatusName::Cheat => None,
            _ => Some(match state.winner {
                Some(winner) => Outcome::Win(to_color(winner)),
                None => Outcome::Draw,
            }),
        };
        println!(
            "[Lichess] Game {} over: {:?}, {outcome:?}.",
            self.id, state.status
        );
        let Some(outcome) = outcome else {
            return;
        };

        if let Some(collector) = &self.bot.collector {
            if !self.positions.is_empty() {
                match replay(&self.initial_fen, &state.moves) {
                    Ok(final_board) => {
                        let simulation = Simulation {
                            positions: std::mem::take(&mut self.positions),
                            final_board,
                            outcome: Some(outcome),
                        };
                        if collector
                            .send_async(CollectorMessage::FinishedGame(simulation))
                            .await
                            .is_err()
                        {
                            eprintln!("[Lichess] Game {}: the collector stopped.", self.id);
                        }
                    }
                    Err(error) => eprintln!(
                        "[Lichess] Game {}: not recorded, final position invalid: {error}",
                        self.id
                    ),
                }
            }
        }

        self.offer_rematch().await;
    }

    async fn offer_rematch(&self) {
        let Some(opponent) = &self.opponent else {
            return;
        };
        self.bot.record_game(opponent);
        if self.opponent_is_bot {
            let Some(change) = self.bot.rating_change(&self.id).await else {
                println!("[Lichess] Not offering {opponent} a rematch: no rating change reported.");
                return;
            };
            if !self.bot.rating_to_gain(opponent) {
                println!(
                    "[Lichess] Not offering {opponent} a rematch: no rating to gain ({change:+} \
                     in this game)."
                );
                return;
            }
        }
        if self.bot.opponent_limit_reached(opponent) {
            println!("[Lichess] Not offering {opponent} a rematch: played them enough for now.");
            return;
        }
        if self.bot.challenge_pause_left().is_some() {
            println!("[Lichess] Not offering {opponent} a rematch: challenges are rate limited.");
            return;
        }
        let color = match self.us {
            Color::White => LichessChallengeColor::Black,
            Color::Black => LichessChallengeColor::White,
        };
        let challenges = self.bot.client.challenges();
        let mut request = challenges.challenge(opponent).color(color);
        if let Some(rated) = self.rated {
            request = request.rated(rated);
        }
        if let Some((initial, increment)) = self.clock {
            request = request.clock(initial, increment);
        }
        let result = request.send().await;
        self.bot.note_challenge_result(&result);
        match result {
            Ok(_) => println!("[Lichess] Offered {opponent} a rematch."),
            Err(error) => eprintln!("[Lichess] Could not offer {opponent} a rematch: {error}"),
        }
    }
}

fn to_color(color: LichessColor) -> Color {
    match color {
        LichessColor::White => Color::White,
        LichessColor::Black => Color::Black,
    }
}

/// Search settings for one move while `active_games` are played. `collect_data`: the game is recorded as training data, so the
/// root gets Dirichlet noise and policy temperature.
fn search_settings(active_games: usize, collect_data: bool) -> SearchSettings {
    SearchSettings {
        fpu: FPUSettings {
            root_fpu: FpuMode::Fixed(0.5),
            children_fpu: FpuMode::Fixed(0.5),
        },
        wdl: EvalMode::Wdl,
        moves_left: Some(MovesLeftSettings {
            moves_left_weight: 0.03,
            moves_left_clip: 20.0,
            moves_left_sharpness: 0.5,
        }),
        c_puct: CPUCTSettings {
            root_c_puct: 3.0,
            children_c_puct: 2.0,
        },
        max_nodes: Some(MAX_TIMED_VISITS / active_games as u128),
        alpha: 0.3,
        eps: 0.25,
        // root noise and policy temperature only when the game is training data
        search_type: if collect_data {
            TypeRequest::TrainerSearch(None)
        } else {
            TypeRequest::NonTrainerSearch
        },
        pst: PSTSettings {
            root_pst: 1.75,
            children_pst: 1.5,
        },
        batch_size: (LEAVES_IN_FLIGHT / active_games).max(1),
    }
}

/// Correspondence and unlimited games report no (or a huge) clock.
fn is_unlimited(state: &LichessGameState) -> bool {
    let no_clock = state.wtime <= 0 && state.btime <= 0 && state.winc <= 0 && state.binc <= 0;
    no_clock || state.wtime >= 86_400_000 || state.btime >= 86_400_000
}

/// Time to search one move, and how much longer to wait for a network that does not answer.
///
/// Every game has its own clock, so the time is not shared between games.
fn search_time(state: &LichessGameState, us: Color) -> (Duration, Duration) {
    if is_unlimited(state) {
        return (NO_CLOCK_SEARCH_TIME, SEARCH_TIMEOUT_GRACE);
    }
    let (clock, increment) = match us {
        Color::White => (state.wtime, state.winc),
        Color::Black => (state.btime, state.binc),
    };
    let (clock, increment) = (clock.max(0) as u64, increment.max(0) as u64);
    let budget = time_budget(clock, increment, MOVES_TO_GO, MOVE_OVERHEAD_MS).min(MAX_SEARCH_TIME);
    (budget, SEARCH_TIMEOUT_GRACE.min(Duration::from_millis(clock / 4)))
}

/// The network's favourite move if it has evaluated `bs`, otherwise any legal move.
fn move_without_search(
    bs: &BoardStack,
    cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
) -> Option<Move> {
    let Some(evaluation) = cache.get(&CacheEntryKey::new(bs)) else {
        return first_legal_move(bs.board());
    };
    let mut moves = Vec::new();
    bs.board().generate_moves(|m| {
        moves.extend(m);
        false
    });
    moves
        .into_iter()
        .zip(&evaluation.policy)
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(mv, _)| mv)
}

/// The highest evaluation, from our point of view, at which we want a draw; `None` if we want one
/// whatever the evaluation.
///
/// The less time the opponent has, in itself and compared with us, the worse a position we play
/// on. That only makes sense if we can win on time: with a bare king (`can_win` is false) the game
/// is a draw when the opponent's time runs out.
fn draw_max_value(state: &LichessGameState, us: Color, can_win: bool) -> Option<f32> {
    if is_unlimited(state) {
        return Some(DRAW_MAX_VALUE);
    }
    let (ours, theirs, their_increment) = match us {
        Color::White => (state.wtime, state.btime, state.binc),
        Color::Black => (state.btime, state.wtime, state.winc),
    };
    if ours <= DRAW_LOW_TIME_MS && (theirs >= ours || !can_win) {
        return None;
    }
    if !can_win {
        return Some(DRAW_MAX_VALUE);
    }
    let theirs = (theirs + INCREMENT_MOVES * their_increment).max(0) as f32;
    let low = (1.0 - theirs / OPPONENT_LOW_TIME_MS).max(0.0);
    let lower_than_ours = (1.0 - theirs / ours.max(1) as f32).max(0.0);
    Some(DRAW_MAX_VALUE - MAX_TIME_TOLERANCE * low * lower_than_ours)
}

/// Replays a Lichess game into a `BoardStack`, keeping the history needed to detect repetitions.
///
/// Lichess keeps playing after positions our rules call drawn until a player claims the draw.
/// The history is dropped from such a position on, because `BoardStack` will not play past it.
fn replay(initial_fen: &str, moves: &str) -> Result<BoardStack, BoxError> {
    let board = if initial_fen == "startpos" {
        Board::default()
    } else {
        Board::from_fen(initial_fen, false)
            .map_err(|error| format!("invalid initial FEN {initial_fen:?}: {error:?}"))?
    };
    let mut bs = BoardStack::new(board);
    let mut without_history: Option<Board> = None;
    for uci in moves.split_whitespace() {
        let board = without_history.as_ref().unwrap_or(bs.board());
        let mv = parse_uci_move(board, uci)
            .filter(|&mv| board.is_legal(mv))
            .ok_or_else(|| format!("illegal move {uci} in {board}"))?;
        match &mut without_history {
            Some(board) => board.play_unchecked(mv),
            None if bs.is_terminal() => {
                let mut board = bs.board().clone();
                board.play_unchecked(mv);
                without_history = Some(board);
            }
            None => bs.play(mv),
        }
    }
    Ok(without_history.map_or(bs, BoardStack::new))
}

/// Parses a standard UCI move. cozy-chess encodes castling as the king capturing its rook.
fn parse_uci_move(board: &Board, uci: &str) -> Option<Move> {
    let mut mv: Move = uci.parse().ok()?;
    if board.piece_on(mv.from) == Some(Piece::King) {
        mv.to = match (mv.from, mv.to) {
            (Square::E1, Square::G1) => Square::H1,
            (Square::E1, Square::C1) => Square::A1,
            (Square::E8, Square::G8) => Square::H8,
            (Square::E8, Square::C8) => Square::A8,
            _ => mv.to,
        };
    }
    Some(mv)
}

fn first_legal_move(board: &Board) -> Option<Move> {
    let mut first = None;
    board.generate_moves(|moves| {
        first = moves.into_iter().next();
        first.is_some()
    });
    first
}

#[cfg(test)]
mod tests {
    use super::*;
    use tzrust::dataformat::ZeroValuesAbs;

    #[test]
    fn replay_tracks_side_to_move_and_castling() {
        let bs = replay("startpos", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1").unwrap();
        assert_eq!(bs.board().side_to_move(), Color::Black);
        assert_eq!(bs.board().piece_on(Square::G1), Some(Piece::King));
        assert_eq!(bs.board().piece_on(Square::F1), Some(Piece::Rook));
    }

    #[test]
    fn replay_keeps_repetition_history() {
        let bs = replay("startpos", "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8").unwrap();
        assert!(
            bs.is_terminal(),
            "threefold repetition must be visible to the search"
        );
    }

    #[test]
    fn replay_continues_past_an_unclaimed_draw() {
        let bs = replay("startpos", "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 e2e4").unwrap();
        assert!(!bs.is_terminal());
        assert_eq!(bs.board().side_to_move(), Color::Black);
    }

    #[test]
    fn games_share_the_leaves_in_flight() {
        for collect_data in [false, true] {
            let leaves = |games| search_settings(games, collect_data).batch_size;
            assert_eq!(leaves(1), LEAVES_IN_FLIGHT);
            assert_eq!(leaves(4), LEAVES_IN_FLIGHT / 4);
            assert!(leaves(LEAVES_IN_FLIGHT * 2) >= 1);
        }
    }

    fn state(wtime: i64, winc: i64) -> LichessGameState {
        serde_json::from_str(&format!(
            r#"{{"type":"gameState","moves":"","wtime":{wtime},"btime":30000,"winc":{winc},"binc":0,"status":"started"}}"#
        ))
        .unwrap()
    }

    /// `draw_max_value` for White with these clocks (ms) and increment (ms).
    fn draw_limit(ours: i64, theirs: i64, increment: i64, can_win: bool) -> Option<f32> {
        let mut state = state(ours, increment);
        (state.btime, state.binc) = (theirs, increment);
        let limit = draw_max_value(&state, Color::White, can_win);
        // the same clocks seen from the other side
        (state.wtime, state.btime) = (theirs, ours);
        assert_eq!(draw_max_value(&state, Color::Black, can_win), limit);
        limit
    }

    #[test]
    fn a_draw_is_wanted_when_not_better_if_nobody_is_short_of_time() {
        assert_eq!(draw_limit(60_000, 60_000, 0, true), Some(0.0));
        assert_eq!(draw_limit(600_000, 40_000, 0, true), Some(0.0));
    }

    #[test]
    fn the_less_time_the_opponent_has_the_worse_a_position_we_play_on() {
        let limits = [20_000, 15_000, 10_000, 5_000, 1_000]
            .map(|theirs| draw_limit(40_000, theirs, 0, true).unwrap());
        assert!(limits.windows(2).all(|pair| pair[1] < pair[0]), "{limits:?}");
        assert!(limits[2] < -0.2 && limits[4] < -0.6, "{limits:?}");
        // a lost position is not worth a try at any clock
        assert!(draw_limit(600_000, 1, 0, true).unwrap() >= -0.8);
    }

    #[test]
    fn short_of_time_ourselves_we_want_a_draw_unless_the_opponent_has_even_less() {
        assert_eq!(draw_limit(5_000, 60_000, 0, true), None);
        assert_eq!(draw_limit(5_000, 5_000, 0, true), None);
        assert!(draw_limit(8_000, 2_000, 0, true).unwrap() < 0.0);
    }

    #[test]
    fn nobody_plays_for_time_with_an_increment_or_a_bare_king() {
        assert_eq!(draw_limit(60_000, 5_000, 2_000, true), Some(0.0));
        assert_eq!(draw_limit(60_000, 1_000, 0, false), Some(0.0));
    }

    #[test]
    fn games_without_a_clock_have_no_time_trouble() {
        assert_eq!(draw_limit(0, 0, 0, true), Some(0.0));
    }

    #[test]
    fn search_time_never_exceeds_the_clock() {
        for clock in [1, 100, 500, 2_000, 60_000, 1_800_000] {
            for increment in [0, 2_000, 60_000] {
                let (budget, grace) = search_time(&state(clock, increment), Color::White);
                let total = (budget + grace).as_millis() as i64;
                assert!(total <= clock, "{total} ms of {clock}+{increment}");
            }
        }
        let (budget, _) = search_time(&state(60_000, 0), Color::White);
        assert!(budget >= Duration::from_millis(1_500), "1+0: {budget:?}");
        let (budget, _) = search_time(&state(1_800_000, 0), Color::White);
        assert_eq!(budget, MAX_SEARCH_TIME);
    }

    #[test]
    fn without_a_search_the_move_comes_from_the_policy_if_there_is_one() {
        let bs = replay("startpos", "").unwrap();
        let mut cache = LruCache::new(NonZeroUsize::new(4).unwrap());
        assert!(move_without_search(&bs, &mut cache).is_some());

        let mut moves = Vec::new();
        bs.board().generate_moves(|m| {
            moves.extend(m);
            false
        });
        let wanted: Move = "e2e4".parse().unwrap();
        let policy = moves.iter().map(|&mv| (mv == wanted) as u8 as f32).collect();
        let values = ZeroValuesAbs::zeros();
        cache.put(CacheEntryKey::new(&bs), ZeroEvaluationAbs { values, policy });
        assert_eq!(move_without_search(&bs, &mut cache), Some(wanted));
    }

    #[test]
    fn replay_rejects_illegal_moves() {
        assert!(replay("startpos", "e2e5").is_err());
    }

    #[test]
    fn castling_is_sent_in_standard_notation() {
        let bs = replay("startpos", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6").unwrap();
        let castle = parse_uci_move(bs.board(), "e1g1").unwrap();
        assert!(bs.board().is_legal(castle));
        assert_eq!(
            check_castling_move_on_output(&bs, castle).to_string(),
            "e1g1"
        );
    }
}
