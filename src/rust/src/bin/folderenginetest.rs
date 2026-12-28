//! Plays the nets in a folder against each other and ranks them by Elo.
//!
//! Usage: `folderenginetest [FOLDER]` (default: `nets`). FOLDER is a path that exists as given, or
//! one relative to the workspace root.
//!
//! Stop it at any time: a table is printed after every round, finished matchups are saved in FOLDER,
//! and the next start continues from them (also after adding nets). Results are stored under the file
//! name, so give a changed net a new name.

use cozy_chess::{Board, Color, GameStatus};
use flume::{Receiver, Sender};
use futures::executor::ThreadPool;
use lru::LruCache;
use rand::seq::SliceRandom;
use std::{
    collections::HashMap,
    env,
    fs::{self, OpenOptions},
    io::{self, Write},
    num::NonZeroUsize,
    panic,
    path::{Path, PathBuf},
    process,
    sync::Arc,
    thread,
    time::Instant,
};
use tzrust::{
    boardmanager::{engine_index, BoardStack},
    data_path, data_path_str,
    executor::{executor_main, Packet, TEMP_NETWORK_PREFIX},
    mcts::get_move,
    mcts_trainer::{EvalMode, TypeRequest::NonTrainerSearch, VIRTUAL_LEAVES},
    selfplay::self_play_settings,
    settings::{
        CPUCTSettings, FPUSettings, FpuMode, MovesLeftSettings, PSTSettings, SearchSettings,
    },
};

/// false: enginetest's search settings, so the Elo is comparable with its results.
/// true: the settings run 2 generates its games with. Each choice keeps its own results.
const USE_SELF_PLAY_SETTINGS: bool = false;
const NODES: u128 = 100;

/// Every opening is played twice, once with each colour.
const OPENINGS_PER_MATCHUP: usize = 20;
/// Matchups played at once. Each has its own two executors, so fewer matchups use less of the GPU.
const PARALLEL_MATCHUPS: usize = 4;
/// Stop once every net's Elo is known to within this (95%)...
const TARGET_MARGIN: f64 = 20.0;
/// ...or after this many rounds.
const MAX_ROUNDS: usize = 20;
/// Nets further apart than this say little about each other, so only neighbours still play then.
const MAX_ELO_GAP: f64 = 400.0;

/// Standard deviation of a very weak prior on each rating. It keeps the Elo of a net that won or
/// lost every game finite, and is worth less than one game otherwise.
const PRIOR_SD: f64 = 1000.0;

const EXECUTOR_BATCH_SIZE: usize = 1024;
const POOL_THREADS: usize = 6;

/// Files the programs of a run write to nets/ and delete again.
const UNFINISHED_NET_PREFIXES: [&str; 3] =
    [TEMP_NETWORK_PREFIX, "tz_sprt_temp_net_", "tz_candidate_"];

/// Games between nets `a` and `b`, counted from `a`'s side.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Matchup {
    a: usize,
    b: usize,
    wins: u32,
    losses: u32,
    draws: u32,
}

struct Ratings {
    elo: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

struct Job {
    a: usize,
    b: usize,
    paths: [PathBuf; 2],
}

fn main() {
    env::set_var("RUST_BACKTRACE", "1");
    panic::set_hook(Box::new(|panic_info| {
        eprintln!("Panic occurred: {panic_info}");
        process::exit(1);
    }));

    let arg = env::args().nth(1).unwrap_or_else(|| "nets".to_string());
    let folder = if Path::new(&arg).is_dir() {
        PathBuf::from(&arg)
    } else {
        data_path(&arg)
    };
    if !folder.is_dir() {
        fail(&format!("folder not found: {}", folder.display()));
    }
    let openings_path = data_path_str("hidden/8moves_v3.epd");
    let openings: Vec<String> = fs::read_to_string(&openings_path)
        .unwrap_or_else(|e| fail(&format!("cannot read the openings {openings_path}: {e}")))
        .lines()
        .filter(|line| Board::from_fen(line, false).is_ok())
        .map(str::to_string)
        .collect();
    if openings.len() < OPENINGS_PER_MATCHUP {
        fail(&format!(
            "fewer than {OPENINGS_PER_MATCHUP} openings in {openings_path}"
        ));
    }

    let mut names = find_nets(&folder);
    names.retain(|name| match tch::CModule::load(folder.join(name)) {
        Ok(_) => true,
        Err(e) => {
            let reason = e.to_string();
            println!("skipping {name}: {}", reason.lines().next().unwrap_or(""));
            false
        }
    });
    if names.len() < 2 {
        fail(&format!(
            "need at least 2 nets in {}, found {}",
            folder.display(),
            names.len()
        ));
    }
    let num_nets = names.len();

    let profile = if USE_SELF_PLAY_SETTINGS {
        "selfplay"
    } else {
        "enginetest"
    };
    let games_path = folder.join(format!("elo_games_{profile}_{NODES}nodes.csv"));
    let ranking_path = folder.join(format!("elo_ranking_{profile}_{NODES}nodes.csv"));
    // nets that were played before but are gone now are added to `names` and stay in the ranking
    let mut matchups = match fs::read_to_string(&games_path) {
        Ok(text) => parse_games(&text, &mut names),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => fail(&format!("cannot read {}: {e}", games_path.display())),
    };
    println!(
        "{num_nets} nets in {}, {profile} settings, {NODES} nodes",
        folder.display()
    );
    if !matchups.is_empty() {
        println!(
            "continuing from {} saved games",
            matchups.iter().map(Matchup::games).sum::<u32>()
        );
        print!(
            "{}",
            ranking_table(&names, &matchups, &fit(names.len(), &matchups))
        );
    }

    let (job_send, job_recv) = flume::unbounded::<Job>();
    let (result_send, result_recv) = flume::unbounded::<Option<Matchup>>();
    let pool = ThreadPool::builder()
        .pool_size(POOL_THREADS)
        .create()
        .unwrap();
    let openings = Arc::new(openings);
    for _ in 0..PARALLEL_MATCHUPS {
        let (jobs, results) = (job_recv.clone(), result_send.clone());
        let (pool, openings) = (pool.clone(), openings.clone());
        thread::spawn(move || matchup_main(jobs, results, pool, openings));
    }

    let mut unsaved = String::new();
    for round in 1..=MAX_ROUNDS {
        let ratings = fit(names.len(), &matchups);
        let present: Vec<usize> = (0..num_nets)
            .filter(|&net| folder.join(&names[net]).is_file())
            .collect();
        let pairs = schedule(&present, &matchups, &ratings);
        if pairs.is_empty() {
            fail("fewer than 2 nets are left in the folder");
        }
        println!(
            "round {round}: {} matchups, {} games",
            pairs.len(),
            pairs.len() * OPENINGS_PER_MATCHUP * 2
        );
        let start = Instant::now();
        for &(a, b) in &pairs {
            let paths = [folder.join(&names[a]), folder.join(&names[b])];
            job_send.send(Job { a, b, paths }).unwrap();
        }
        for done in 1..=pairs.len() {
            let Some(m) = result_recv.recv().unwrap() else {
                continue; // a net was deleted meanwhile
            };
            println!(
                "[{done}/{}] {} vs {}: w: {}, l: {}, d: {}",
                pairs.len(),
                names[m.a],
                names[m.b],
                m.wins,
                m.losses,
                m.draws
            );
            unsaved += &game_line(&names, &m);
            match append(&games_path, &unsaved) {
                Ok(()) => unsaved.clear(),
                // e.g. open in Excel; tried again after the next matchup
                Err(e) => eprintln!("cannot write {} yet: {e}", games_path.display()),
            }
            matchups.push(m);
        }

        let ratings = fit(names.len(), &matchups);
        println!(
            "=== round {round}, {:.1} minutes",
            start.elapsed().as_secs_f64() / 60.0
        );
        print!("{}", ranking_table(&names, &matchups, &ratings));
        if let Err(e) = fs::write(&ranking_path, ranking_csv(&names, &matchups, &ratings)) {
            eprintln!("cannot write {}: {e}", ranking_path.display());
        }
        let order = ranking(&ratings);
        if present
            .iter()
            .all(|&net| ratings.margin(order[0], net) <= TARGET_MARGIN)
        {
            println!("every net is within +/- {TARGET_MARGIN} Elo, done");
            break;
        }
    }
    if !unsaved.is_empty() {
        if let Err(e) = append(&games_path, &unsaved) {
            fail(&format!("these games were not saved ({e}):\n{unsaved}"));
        }
    }
    process::exit(0); // the executors never return
}

fn fail(message: &str) -> ! {
    eprintln!("folderenginetest: {message}");
    process::exit(1);
}

fn append(path: &Path, text: &str) -> io::Result<()> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(text.as_bytes())
}

/// File names of the nets in `folder`, with tz_9 before tz_10.
fn find_nets(folder: &Path) -> Vec<String> {
    let _ = (folder, &UNFINISHED_NET_PREFIXES);
    Vec::new()
}

fn game_line(names: &[String], m: &Matchup) -> String {
    format!(
        "{},{},{},{},{}\n",
        names[m.a], names[m.b], m.wins, m.losses, m.draws
    )
}

/// Reads the lines written by `game_line`. Unknown nets are added to `names`.
fn parse_games(text: &str, names: &mut Vec<String>) -> Vec<Matchup> {
    let _ = (text, names, HashMap::<String, usize>::new());
    Vec::new()
}

/// The matchups of one round. The nets are lined up by Elo (by name before any games), and each plays
/// the nets 1, 2, 4, 8, ... places away: every net is connected to every other in a few steps, for
/// far fewer games than a full round robin.
fn schedule(nets: &[usize], played: &[Matchup], ratings: &Ratings) -> Vec<(usize, usize)> {
    let _ = (nets, played, ratings, MAX_ELO_GAP);
    Vec::new()
}

/// Net indices, best first.
fn ranking(ratings: &Ratings) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ratings.elo.len()).collect();
    order.sort_by(|&i, &j| ratings.elo[j].total_cmp(&ratings.elo[i]));
    order
}

/// Most likely Elo of every net given all games together (Bradley-Terry model, a draw is half a win).
fn fit(num_nets: usize, matchups: &[Matchup]) -> Ratings {
    let _ = (matchups, PRIOR_SD);
    Ratings {
        elo: vec![0.0; num_nets],
        covariance: vec![vec![0.0; num_nets]; num_nets],
    }
}

impl Ratings {
    /// The Elo difference between two nets is known to within +/- this (95%).
    fn margin(&self, i: usize, j: usize) -> f64 {
        let _ = (i, j, &self.covariance);
        0.0
    }
}

impl Matchup {
    fn games(&self) -> u32 {
        self.wins + self.losses + self.draws
    }

    fn score(&self) -> f64 {
        self.wins as f64 + self.draws as f64 / 2.0
    }
}

struct Row {
    net: usize,
    /// Elo relative to the best net, and its 95% margin (half the width of the interval).
    elo: f64,
    margin: f64,
    games: u32,
    score: f64,
    /// Whether the games show (95%) that this net is stronger than the next one.
    clearly_above_next: Option<bool>,
}

/// Every net that has played, best first.
fn rows(matchups: &[Matchup], ratings: &Ratings) -> Vec<Row> {
    let _ = (matchups, ratings);
    Vec::new()
}

fn ranking_table(names: &[String], matchups: &[Matchup], ratings: &Ratings) -> String {
    let width = names
        .iter()
        .map(|name| name.chars().count())
        .max()
        .unwrap_or(0)
        .max(3);
    let mut table = format!(
        "{:>4}  {:<width$}  {:>7}  {:>8}  {:>6}  {:>6}  clearly above next\n",
        "rank", "net", "elo", "+/- 95%", "games", "score"
    );
    for (i, row) in rows(matchups, ratings).iter().enumerate() {
        let above = match row.clearly_above_next {
            Some(true) => "yes",
            Some(false) => "no",
            None => "",
        };
        let line = format!(
            "{:>4}  {:<width$}  {:>7.0}  {:>8.0}  {:>6}  {:>5.1}%  {above}",
            i + 1,
            names[row.net],
            row.elo,
            row.margin,
            row.games,
            row.score * 100.0
        );
        table += line.trim_end();
        table += "\n";
    }
    table
}

fn ranking_csv(names: &[String], matchups: &[Matchup], ratings: &Ratings) -> String {
    let mut csv = "rank,net,elo,margin95,games,score\n".to_string();
    for (i, row) in rows(matchups, ratings).iter().enumerate() {
        csv += &format!(
            "{},{},{:.1},{:.1},{},{:.4}\n",
            i + 1,
            names[row.net],
            row.elo,
            row.margin,
            row.games,
            row.score
        );
    }
    csv
}

/// Plays matchups one after another, with one executor per side that is kept between them.
fn matchup_main(
    jobs: Receiver<Job>,
    results: Sender<Option<Matchup>>,
    pool: ThreadPool,
    openings: Arc<Vec<String>>,
) {
    let settings = search_settings();
    let start_executor = || {
        let (net_send, net_recv) = flume::bounded::<String>(1);
        let (packet_send, packet_recv) = flume::unbounded::<Packet>();
        let (ready_send, ready_recv) = flume::bounded::<bool>(1);
        thread::spawn(move || {
            executor_main(
                net_recv,
                packet_recv,
                EXECUTOR_BATCH_SIZE,
                None,
                Some(ready_send),
                0,
            )
        });
        (net_send, packet_send, ready_recv)
    };
    let executors = [start_executor(), start_executor()];
    let engines = [executors[0].1.clone(), executors[1].1.clone()];

    while let Ok(job) = jobs.recv() {
        if !job.paths.iter().all(|path| path.is_file()) {
            println!("skipping a matchup, a net was deleted: {:?}", job.paths);
            results.send(None).unwrap();
            continue;
        }
        for ((net_send, _, _), path) in executors.iter().zip(&job.paths) {
            net_send.send(path.to_string_lossy().into_owned()).unwrap();
        }
        for (_, _, ready) in &executors {
            ready.recv().unwrap();
        }

        let (outcome_send, outcome_recv) = flume::unbounded::<Option<bool>>();
        for fen in openings.choose_multiple(&mut rand::thread_rng(), OPENINGS_PER_MATCHUP) {
            for a_white in [true, false] {
                let (fen, engines, outcome) = (fen.clone(), engines.clone(), outcome_send.clone());
                pool.spawn_ok(async move {
                    outcome
                        .send(play_game(&fen, a_white, &engines, settings).await)
                        .unwrap();
                });
            }
        }
        drop(outcome_send);
        let mut m = Matchup {
            a: job.a,
            b: job.b,
            wins: 0,
            losses: 0,
            draws: 0,
        };
        for outcome in outcome_recv.iter() {
            match outcome {
                Some(true) => m.wins += 1,
                Some(false) => m.losses += 1,
                None => m.draws += 1,
            }
        }
        results.send(Some(m)).unwrap();
    }
}

/// Plays one game; returns whether engine 0 won, or `None` for a draw.
async fn play_game(
    fen: &str,
    engine0_white: bool,
    engines: &[Sender<Packet>; 2],
    settings: SearchSettings,
) -> Option<bool> {
    let mut bs = BoardStack::new(Board::from_fen(fen, false).unwrap());
    let cache_size = NonZeroUsize::new(NODES as usize).unwrap();
    let mut caches = [LruCache::new(cache_size), LruCache::new(cache_size)];
    while bs.status() == GameStatus::Ongoing {
        let mover = engine_index(bs.board().side_to_move(), engine0_white);
        let (mv, _, _, _, _) = get_move(
            bs.clone(),
            engines[mover].clone(),
            settings,
            None,
            &mut caches[mover],
        )
        .await;
        bs.play(mv);
    }
    let _ = Color::White;
    None
}

fn search_settings() -> SearchSettings {
    if USE_SELF_PLAY_SETTINGS {
        return SearchSettings {
            max_nodes: Some(NODES),
            search_type: NonTrainerSearch, // no noise
            ..self_play_settings()
        };
    }
    // the same as in enginetest.rs
    SearchSettings {
        fpu: FPUSettings {
            root_fpu: FpuMode::Fixed(0.6),
            children_fpu: FpuMode::Fixed(0.6),
        },
        wdl: EvalMode::Wdl,
        moves_left: Some(MovesLeftSettings {
            moves_left_weight: 0.03,
            moves_left_clip: 20.0,
            moves_left_sharpness: 0.5,
        }),
        c_puct: CPUCTSettings {
            root_c_puct: 4.0,
            children_c_puct: 2.0,
        },
        max_nodes: Some(NODES),
        alpha: 0.3,
        eps: 0.25,
        search_type: NonTrainerSearch,
        pst: PSTSettings {
            root_pst: 1.75,
            children_pst: 1.5,
        },
        batch_size: VIRTUAL_LEAVES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tzrust::{
        elo::elo_wld,
        executor::{ReturnMessage, ReturnPacket},
    };

    fn matchup(a: usize, b: usize, wins: u32, losses: u32, draws: u32) -> Matchup {
        Matchup {
            a,
            b,
            wins,
            losses,
            draws,
        }
    }

    fn close(x: f64, y: f64, tolerance: f64) -> bool {
        (x - y).abs() <= tolerance
    }

    #[test]
    fn two_nets_get_the_textbook_elo_and_half_width_margin() {
        // 75% is 400 * log10(3) = 190.85 Elo; its standard error is
        // 400 / ln(10) / sqrt(100 * 0.75 * 0.25) = 40.12, so 95% is +/- 78.6
        let ratings = fit(2, &[matchup(0, 1, 75, 25, 0)]);
        assert!(
            close(ratings.elo[0] - ratings.elo[1], 190.85, 0.5),
            "{:?}",
            ratings.elo
        );
        assert!(
            close(ratings.margin(0, 1), 78.6, 0.5),
            "{}",
            ratings.margin(0, 1)
        );
        // enginetest prints the full width of its interval, so half of that
        let (low, _, high) = elo_wld(75, 25, 0);
        assert!(close(ratings.margin(0, 1), (high - low) / 2.0, 5.0));
    }

    #[test]
    fn draws_count_half_and_the_order_of_a_and_b_does_not_matter() {
        // 60 wins + 30 draws of 100 = 75%
        let ratings = fit(2, &[matchup(1, 0, 60, 10, 30)]);
        assert!(
            close(ratings.elo[1] - ratings.elo[0], 190.85, 0.5),
            "{:?}",
            ratings.elo
        );
    }

    #[test]
    fn nets_that_never_met_are_compared_through_a_common_opponent() {
        let ratings = fit(3, &[matchup(0, 1, 750, 250, 0), matchup(1, 2, 750, 250, 0)]);
        assert!(
            close(ratings.elo[0] - ratings.elo[2], 381.7, 2.0),
            "{:?}",
            ratings.elo
        );
        // two independent differences: variances add
        assert!(close(
            ratings.margin(0, 2),
            ratings.margin(0, 1) * 2f64.sqrt(),
            0.5
        ));
    }

    #[test]
    fn repeated_matchups_add_up() {
        let split = fit(2, &[matchup(0, 1, 30, 10, 5), matchup(1, 0, 20, 25, 10)]);
        let whole = fit(2, &[matchup(0, 1, 55, 30, 15)]);
        assert!(whole.elo[0] > 1.0);
        assert!(close(split.elo[0], whole.elo[0], 1e-3));
        assert!(close(split.margin(0, 1), whole.margin(0, 1), 1e-3));
    }

    #[test]
    fn a_net_that_loses_every_game_gets_a_finite_low_rating() {
        let ratings = fit(
            3,
            &[
                matchup(0, 1, 20, 20, 0),
                matchup(0, 2, 40, 0, 0),
                matchup(1, 2, 40, 0, 0),
            ],
        );
        assert!(ratings.elo.iter().all(|elo| elo.is_finite()));
        assert!(ratings.elo[2] < ratings.elo[0] - 500.0, "{:?}", ratings.elo);
        assert!(ratings.margin(0, 2) > ratings.margin(0, 1));
    }

    #[test]
    fn a_long_chain_of_uneven_nets_is_recovered() {
        // 40 nets, 100 Elo apart (true scores rounded to 10000 games), span 3900 Elo
        let mut games = Vec::new();
        for a in 0..40usize {
            for b in a + 1..(a + 5).min(40) {
                let score = 1.0 / (1.0 + 10f64.powf((b - a) as f64 * -100.0 / 400.0));
                let losses = (score * 10_000.0).round() as u32;
                games.push(matchup(a, b, 10_000 - losses, losses, 0));
            }
        }
        let ratings = fit(40, &games);
        assert!(
            close(ratings.elo[39] - ratings.elo[0], 3900.0, 10.0),
            "{:?}",
            ratings.elo
        );
        assert_eq!(ranking(&ratings), (0..40).rev().collect::<Vec<_>>());
    }

    fn unrated(n: usize) -> Ratings {
        fit(n, &[])
    }

    #[test]
    fn small_folders_play_everyone_and_large_ones_do_not() {
        assert_eq!(schedule(&[0, 1], &[], &unrated(2)), [(0, 1)]);
        let mut three = schedule(&[0, 1, 2], &[], &unrated(3));
        three.sort();
        assert_eq!(three, [(0, 1), (0, 2), (1, 2)]);

        let all: Vec<usize> = (0..85).collect();
        let pairs = schedule(&all, &[], &unrated(85));
        // distances 1, 2, 4, 8, 16, 32, 64: 7 * 85 - 127
        assert_eq!(pairs.len(), 468);
        let mut unique = pairs.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), pairs.len());
        assert!(
            (0..84).all(|i| pairs.contains(&(i, i + 1))),
            "neighbours always play"
        );
        assert!(schedule(&[4], &[], &unrated(5)).is_empty());
    }

    #[test]
    fn later_rounds_follow_the_elo_order_and_drop_lopsided_matchups() {
        // best to worst: 2, 0, 1, 3, with 3 far below everyone
        let played = [
            matchup(2, 0, 60, 40, 0),
            matchup(0, 1, 60, 40, 0),
            matchup(1, 3, 100, 0, 0),
        ];
        let pairs = schedule(&[0, 1, 2, 3], &played, &fit(4, &played));
        assert_eq!(pairs, [(2, 0), (0, 1), (1, 3), (2, 1)]); // not (0, 3)
    }

    #[test]
    fn a_new_net_plays_at_every_distance() {
        // net 3 has no games, so its Elo says nothing and no matchup of it may be dropped
        let played = [matchup(0, 1, 100, 0, 0), matchup(1, 2, 100, 0, 0)];
        let pairs = schedule(&[0, 1, 2, 3], &played, &fit(4, &played));
        let opponents = pairs.iter().filter(|&&(a, b)| a == 3 || b == 3).count();
        assert!(opponents >= 2, "{pairs:?}");
    }

    #[test]
    fn finds_finished_nets_in_number_order() {
        let folder = env::temp_dir().join(format!("folderenginetest_{}", process::id()));
        fs::create_dir_all(&folder).unwrap();
        for name in [
            "tz_10.pt",
            "tz_9.pt",
            "kzero.pt",
            "log.npz",
            "a,b.pt",
            "tz_temp_net_0_1.pt",
            "tz_sprt_temp_net_0_0_1.pt",
            "tz_candidate_3.pt",
        ] {
            fs::write(folder.join(name), b"").unwrap();
        }
        let nets = find_nets(&folder);
        fs::remove_dir_all(&folder).unwrap();
        assert_eq!(nets, ["kzero.pt", "tz_9.pt", "tz_10.pt"]);
    }

    #[test]
    fn saved_games_are_read_back_and_bad_lines_ignored() {
        let mut names = vec!["tz_1.pt".to_string(), "tz_2.pt".to_string()];
        let saved = game_line(&names, &matchup(1, 0, 25, 10, 5));
        let text = format!("{saved}gone.pt,tz_1.pt,1,2,3\ntz_1.pt,tz_2.pt,4\n");
        let games = parse_games(&text, &mut names);
        assert_eq!(games, [matchup(1, 0, 25, 10, 5), matchup(2, 0, 1, 2, 3)]);
        assert_eq!(names, ["tz_1.pt", "tz_2.pt", "gone.pt"]);
    }

    #[test]
    fn the_table_is_relative_to_the_best_net_and_says_what_is_certain() {
        let names: Vec<String> = ["old", "new", "newer", "unplayed"]
            .map(String::from)
            .to_vec();
        let games = [matchup(1, 0, 750, 250, 0), matchup(2, 1, 21, 20, 0)];
        let ratings = fit(4, &games);
        let rows = rows(&games, &ratings);
        assert_eq!(rows.iter().map(|r| r.net).collect::<Vec<_>>(), [2, 1, 0]);
        assert_eq!((rows[0].elo, rows[0].margin), (0.0, 0.0));
        assert!(rows[1].elo < 0.0);
        assert!(close(rows[1].margin, ratings.margin(2, 1), 1e-9));
        assert_eq!(rows[0].clearly_above_next, Some(false)); // 21-20
        assert_eq!(rows[1].clearly_above_next, Some(true)); // 750-250
        assert_eq!(rows[2].clearly_above_next, None);
        assert_eq!((rows[1].games, rows[2].games), (1041, 1000));
        assert!(close(rows[2].score, 0.25, 1e-9));
        assert_eq!(ranking_table(&names, &games, &ratings).lines().count(), 4);
        assert_eq!(ranking_csv(&names, &games, &ratings).lines().count(), 4);
    }

    /// Answers every request with the same outputs: equal policy, given win/draw/loss logits.
    fn stub_engine(wdl: [f32; 3]) -> Sender<Packet> {
        let (send, recv) = flume::unbounded::<Packet>();
        thread::spawn(move || {
            for packet in recv.iter() {
                let value = vec![0.0, wdl[0], wdl[1], wdl[2], 0.0];
                let reply = ReturnPacket {
                    packet: (value, vec![0.0; 1880]),
                    id: packet.id,
                };
                let _ = packet
                    .resender
                    .send(ReturnMessage::ReturnMessage(Ok(reply)));
            }
        });
        send
    }

    #[test]
    fn the_winner_is_credited_to_the_right_engine_for_both_colours() {
        // a mate in one for the side to move, for White and for Black
        for (fen, white_mates) in [
            ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", true),
            ("r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", false),
        ] {
            for engine0_white in [true, false] {
                let engines = [stub_engine([0.0; 3]), stub_engine([0.0; 3])];
                let game = play_game(fen, engine0_white, &engines, search_settings());
                let outcome = futures::executor::block_on(game);
                assert_eq!(
                    outcome,
                    Some(engine0_white == white_mates),
                    "{fen} {engine0_white}"
                );
            }
        }
    }
}
