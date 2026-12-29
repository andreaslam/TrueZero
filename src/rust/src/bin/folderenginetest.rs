//! Plays the nets in a folder against each other and ranks them by Elo.
//!
//! Usage: `folderenginetest [FOLDER]` (default: `nets`). FOLDER is a path that exists as given, or
//! one relative to the workspace root.
//!
//! It plays until every net is clearly stronger than the next one in the ranking, or less than
//! `MIN_ELO_GAP` apart. Stop it at any time: a table is printed after every round, finished matchups are saved in FOLDER,
//! and the next start continues from them (also after adding nets). Results are stored under the file
//! name, so give a changed net a new name.

use cozy_chess::{Board, Color, GameStatus};
use flume::{Receiver, RecvTimeoutError, Selector, Sender};
use futures::executor::ThreadPool;
use lru::LruCache;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use std::{
    collections::HashMap,
    env,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    num::NonZeroUsize,
    panic,
    path::{Path, PathBuf},
    process,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
use tch::{CModule, Device, IValue, Kind, Tensor};
use tzrust::{
    boardmanager::{engine_index, BoardStack},
    data_path, data_path_str,
    executor::{
        evaluate, half_precision_is_safe, BatchBuffers, Packet, ReturnMessage, ReturnPacket,
        TEMP_NETWORK_PREFIX,
    },
    mcts::get_move,
    mcts_trainer::{EvalMode, Net, TypeRequest::NonTrainerSearch, VIRTUAL_LEAVES},
    mvs::get_contents,
    selfplay::self_play_settings,
    settings::{
        CPUCTSettings, FPUSettings, FpuMode, MovesLeftSettings, PSTSettings, SearchSettings,
    },
};

/// false: enginetest's search settings, so the Elo is comparable with its results.
/// true: the settings run 2 generates its games with. Each choice keeps its own results.
const USE_SELF_PLAY_SETTINGS: bool = false;
const NODES: u128 = 100;

/// Every opening is played twice, once with each colour. Small folders play more openings, so that
/// a round is long enough to keep the GPU busy.
const MIN_OPENINGS_PER_MATCHUP: usize = 20;
/// Games played at once, over all matchups. More means larger batches, but later first results.
const GAMES_AT_ONCE: usize = 2048;
/// Neighbours in the ranking play on until one is clearly stronger, or until the difference is
/// surely (95%) smaller than this: nets of equal strength would play forever otherwise.
const MIN_ELO_GAP: f64 = 5.0;
/// The gap between neighbours for which "clearly stronger" needs the fewest games. It does not
/// affect how often that is wrong.
const TYPICAL_ELO_GAP: f64 = 20.0;
/// Nets further apart than this say little about each other, so only neighbours still play then.
const MAX_ELO_GAP: f64 = 400.0;

/// Standard deviation of a very weak prior on each rating. It keeps the Elo of a net that won or
/// lost every game finite, and is worth less than one game otherwise.
const PRIOR_SD: f64 = 1000.0;

const INPUT_PLANES: i64 = 21;
const MAX_BATCH_SIZE: usize = 1024;
/// Threads that evaluate positions, each for its own share of the nets: one prepares and unpacks a
/// batch while the batch of the other is on the GPU.
const NUM_EVALUATORS: usize = 2;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

// totals for the progress line
static EVALUATIONS: AtomicU64 = AtomicU64::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);
static MOVES: AtomicU64 = AtomicU64::new(0);

/// Files the programs of a run write to nets/ and delete again.
const UNFINISHED_NET_PREFIXES: [&str; 4] = [
    TEMP_NETWORK_PREFIX,
    "tz_sprt_temp_net_",
    "tz_candidate_",
    "lichess_net_",
];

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

/// One game of matchup number `matchup` of the round.
struct Game {
    matchup: usize,
    a: usize,
    b: usize,
    fen: String,
    a_white: bool,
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
    let mut openings: Vec<String> = fs::read_to_string(&openings_path)
        .unwrap_or_else(|e| fail(&format!("cannot read the openings {openings_path}: {e}")))
        .lines()
        .filter(|line| Board::from_fen(line, false).is_ok())
        .map(str::to_string)
        .collect();
    if openings.len() < MIN_OPENINGS_PER_MATCHUP {
        fail(&format!(
            "fewer than {MIN_OPENINGS_PER_MATCHUP} openings in {openings_path}"
        ));
    }

    // always the same order, so that a pair can go on where it stopped: a repeated opening gives
    // nearly the same game again, which is no new evidence
    openings.shuffle(&mut StdRng::seed_from_u64(0));

    let mut names = find_nets(&folder);
    names.retain(|name| match check_net(&folder.join(name)) {
        Ok(()) => true,
        Err(e) => {
            println!("skipping {name}: {}", e.lines().next().unwrap_or(""));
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
            ranking_table(&names, &matchups, &fit(names.len(), &matchups), num_nets)
        );
    }

    let paths: Vec<PathBuf> = names[..num_nets]
        .iter()
        .map(|name| folder.join(name))
        .collect();
    let engines = Arc::new(start_evaluators(&paths));
    let (game_send, game_recv) = flume::unbounded::<Game>();
    let (result_send, result_recv) = flume::unbounded::<(usize, Option<bool>)>();
    let pool = ThreadPool::builder()
        .pool_size(num_cpus::get().saturating_sub(NUM_EVALUATORS).max(1))
        .create()
        .unwrap();
    for _ in 0..GAMES_AT_ONCE {
        let (games, results, engines) = (game_recv.clone(), result_send.clone(), engines.clone());
        pool.spawn_ok(async move {
            while let Ok(game) = games.recv_async().await {
                let players = [engines[game.a].clone(), engines[game.b].clone()];
                let outcome = play_game(&game.fen, game.a_white, &players, search_settings()).await;
                results.send((game.matchup, outcome)).unwrap();
            }
        });
    }

    let mut unsaved = String::new();
    for round in 1.. {
        let ratings = fit(names.len(), &matchups);
        let mut pairs = next_round(num_nets, &matchups, &ratings, openings.len());
        if pairs.is_empty() {
            break;
        }
        // the games of one net close together: fewer nets are in play at once, so larger batches
        let mut place = vec![0; names.len()];
        for (i, &(a, _)) in pairs.iter().enumerate().rev() {
            place[a] = i;
        }
        pairs.sort_by_key(|&(a, _)| place[a]);

        let new_openings: Vec<&[String]> = pairs
            .iter()
            .map(|&(a, b)| {
                let unused = &openings[openings_used(a, b, &matchups).min(openings.len())..];
                &unused[..openings_per_matchup(pairs.len()).min(unused.len())]
            })
            .collect();
        let num_games = new_openings.iter().map(|o| o.len() * 2).sum();
        println!("round {round}: {} matchups, {num_games} games", pairs.len());
        let start = Instant::now();
        for (matchup, &(a, b)) in pairs.iter().enumerate() {
            for fen in new_openings[matchup] {
                for a_white in [true, false] {
                    let fen = fen.clone();
                    let game = Game {
                        matchup,
                        a,
                        b,
                        fen,
                        a_white,
                    };
                    game_send.send(game).unwrap();
                }
            }
        }

        let mut playing: Vec<Matchup> = pairs
            .iter()
            .map(|&(a, b)| Matchup {
                a,
                b,
                wins: 0,
                losses: 0,
                draws: 0,
            })
            .collect();
        let mut progress = Progress::new();
        let (mut games_done, mut done) = (0, 0);
        while games_done < num_games {
            let result = result_recv.recv_timeout(progress.time_left());
            progress.print_if_due(games_done, num_games);
            let (matchup, outcome) = match result {
                Ok(result) => result,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(e) => panic!("{e}"),
            };
            games_done += 1;
            let m = &mut playing[matchup];
            match outcome {
                Some(true) => m.wins += 1,
                Some(false) => m.losses += 1,
                None => m.draws += 1,
            }
            // only whole matchups count: the games that finish first are not typical
            if m.games() as usize != new_openings[matchup].len() * 2 {
                continue;
            }
            let m = *m;
            done += 1;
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
        print!("{}", ranking_table(&names, &matchups, &ratings, num_nets));
        if let Err(e) = fs::write(
            &ranking_path,
            ranking_csv(&names, &matchups, &ratings, num_nets),
        ) {
            eprintln!("cannot write {}: {e}", ranking_path.display());
        }
    }
    let ratings = fit(names.len(), &matchups);
    let unclear = neighbours(num_nets, &ratings)
        .into_iter()
        .filter(|&(a, b)| ratings.compare(a, b) == Gap::Unclear);
    for (a, b) in unclear {
        println!(
            "{} and {} still overlap, but have played all openings",
            names[a], names[b]
        );
    }
    println!("done: no neighbours are left that more games could separate");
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

/// Adds whole lines to `path`, replacing a half-written last line (left by a full disk, say).
fn append(path: &Path, lines: &str) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let mut saved = Vec::new();
    file.read_to_end(&mut saved)?;
    let whole = saved.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1) as u64;
    file.set_len(whole)?;
    file.seek(SeekFrom::Start(whole))?;
    file.write_all(lines.as_bytes())
}

/// Evaluates one empty board, so that a file that is not a chess net is found before any games.
fn check_net(path: &Path) -> Result<(), String> {
    let device = Device::cuda_if_available();
    let net = CModule::load_on_device(path, device).map_err(|e| e.to_string())?;
    let board = Tensor::zeros([1, INPUT_PLANES, 8, 8], (Kind::Float, device));
    let output = tch::no_grad(|| net.forward_is(&[IValue::Tensor(board)]));
    match output.map_err(|e| e.to_string())? {
        IValue::Tuple(heads) => match &heads[..] {
            [IValue::Tensor(value), IValue::Tensor(policy), ..]
                if value.numel() >= 5 && policy.numel() == get_contents().len() =>
            {
                Ok(())
            }
            _ => Err("its outputs are not a value and a policy".to_string()),
        },
        _ => Err("its outputs are not a value and a policy".to_string()),
    }
}

/// File names of the nets in `folder`, with tz_9 before tz_10.
fn find_nets(folder: &Path) -> Vec<String> {
    let entries = fs::read_dir(folder)
        .unwrap_or_else(|e| fail(&format!("cannot read {}: {e}", folder.display())));
    let mut nets = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".pt") || !entry.path().is_file() {
            continue;
        }
        if UNFINISHED_NET_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            println!("skipping {name}: not a finished net");
        } else if name.contains(',') {
            println!("skipping {name}: a comma in the name would break the results file");
        } else {
            nets.push(name);
        }
    }
    nets.sort_by_cached_key(|name| number_order(name));
    nets
}

fn game_line(names: &[String], m: &Matchup) -> String {
    format!(
        "{},{},{},{},{}\n",
        names[m.a], names[m.b], m.wins, m.losses, m.draws
    )
}

/// Reads the lines written by `game_line`. Unknown nets are added to `names`.
fn parse_games(text: &str, names: &mut Vec<String>) -> Vec<Matchup> {
    let mut index: HashMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), i))
        .collect();
    let mut matchups = Vec::new();
    for line in text.split_inclusive('\n') {
        if !line.ends_with('\n') {
            eprintln!("ignoring the unfinished last line of the saved games: {line}");
            break;
        }
        let line = line.trim_end();
        let fields: Vec<&str> = line.split(',').collect();
        let counts: Vec<u32> = fields
            .iter()
            .skip(2)
            .flat_map(|field| field.parse())
            .collect();
        let (&[a, b, _, _, _], &[wins, losses, draws]) = (&fields[..], &counts[..]) else {
            eprintln!("ignoring a bad line in the saved games: {line}");
            continue;
        };
        let [a, b] = [a, b].map(|name| {
            *index.entry(name.to_string()).or_insert_with(|| {
                names.push(name.to_string());
                names.len() - 1
            })
        });
        matchups.push(Matchup {
            a,
            b,
            wins,
            losses,
            draws,
        });
    }
    matchups
}

/// The matchups of one round. The nets are lined up by Elo (by name before any games), and each plays
/// the nets 1, 2, 4, 8, ... places away: every net is connected to every other in a few steps, for
/// far fewer games than a full round robin.
fn schedule(nets: &[usize], played: &[Matchup], ratings: &Ratings) -> Vec<(usize, usize)> {
    let has_played = |net| played.iter().any(|m| m.a == net || m.b == net);
    let order: Vec<usize> = if played.is_empty() {
        nets.to_vec()
    } else {
        ranking(ratings)
            .into_iter()
            .filter(|net| nets.contains(net))
            .collect()
    };
    let mut pairs = Vec::new();
    let mut distance = 1;
    while distance < order.len() {
        for (&a, &b) in order.iter().zip(&order[distance..]) {
            let lopsided = has_played(a)
                && has_played(b)
                && (ratings.elo[a] - ratings.elo[b]).abs() > MAX_ELO_GAP;
            if distance == 1 || !lopsided {
                pairs.push((a, b));
            }
        }
        distance *= 2;
    }
    pairs
}

/// Neighbours in the ranking of the nets that are still in the folder, which are the first
/// `num_present`.
fn neighbours(num_present: usize, ratings: &Ratings) -> Vec<(usize, usize)> {
    let mut order = ranking(ratings);
    order.retain(|&net| net < num_present);
    order.windows(2).map(|pair| (pair[0], pair[1])).collect()
}

/// How many openings `a` and `b` have played against each other.
fn openings_used(a: usize, b: usize, played: &[Matchup]) -> usize {
    let both = |m: &&Matchup| (m.a, m.b) == (a, b) || (m.a, m.b) == (b, a);
    played
        .iter()
        .filter(both)
        .map(|m| m.games() as usize)
        .sum::<usize>()
        .div_ceil(2)
}

/// The matchups of the next round: `schedule` until every net has played, then only the neighbours
/// in the ranking that still overlap. Empty when nothing is left to find out.
fn next_round(
    num_present: usize,
    played: &[Matchup],
    ratings: &Ratings,
    num_openings: usize,
) -> Vec<(usize, usize)> {
    let mut has_played = vec![false; ratings.elo.len()];
    for m in played {
        has_played[m.a] = true;
        has_played[m.b] = true;
    }
    let mut pairs = if has_played[..num_present].iter().all(|&played| played) {
        let mut overlapping = neighbours(num_present, ratings);
        overlapping.retain(|&(a, b)| ratings.compare(a, b) == Gap::Unclear);
        overlapping
    } else {
        schedule(&(0..num_present).collect::<Vec<_>>(), played, ratings)
    };
    pairs.retain(|&(a, b)| openings_used(a, b, played) < num_openings);
    pairs
}

/// Net indices, best first.
fn ranking(ratings: &Ratings) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ratings.elo.len()).collect();
    order.sort_by(|&i, &j| ratings.elo[j].total_cmp(&ratings.elo[i]));
    order
}

/// Most likely Elo of every net given all games together (Bradley-Terry model, a draw is half a win).
fn fit(num_nets: usize, matchups: &[Matchup]) -> Ratings {
    let scale = std::f64::consts::LN_10 / 400.0;
    let expected = |elo: &[f64], m: &Matchup| 1.0 / (1.0 + (scale * (elo[m.b] - elo[m.a])).exp());
    // log-likelihood plus the prior; ln(1 + e^x) is written to survive large gaps
    let objective = |elo: &[f64]| {
        let softplus = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
        let games: f64 = matchups
            .iter()
            .map(|m| {
                let x = scale * (elo[m.a] - elo[m.b]);
                m.score() * x - m.games() as f64 * softplus(x)
            })
            .sum();
        games - elo.iter().map(|r| r * r).sum::<f64>() / (2.0 * PRIOR_SD * PRIOR_SD)
    };

    let mut prior = vec![vec![0.0; num_nets]; num_nets];
    for (i, row) in prior.iter_mut().enumerate() {
        row[i] = 1.0 / (PRIOR_SD * PRIOR_SD);
    }

    // Newton's method; the objective is concave, so halving bad steps always reaches the maximum
    let mut elo = vec![0.0; num_nets];
    let inverse = 'newton: loop {
        let mut gradient: Vec<f64> = elo.iter().map(|r| -r / (PRIOR_SD * PRIOR_SD)).collect();
        let mut information = prior.clone();
        for m in matchups {
            let p = expected(&elo, m);
            let surplus = scale * (m.score() - m.games() as f64 * p);
            gradient[m.a] += surplus;
            gradient[m.b] -= surplus;
            add_game_weight(&mut information, m, scale * scale * p * (1.0 - p));
        }
        let inverse = inverse(information);
        let step: Vec<f64> = inverse
            .iter()
            .map(|row| row.iter().zip(&gradient).map(|(c, g)| c * g).sum())
            .collect();
        if step.iter().all(|s: &f64| s.abs() < 1e-6) {
            break inverse;
        }
        let current = objective(&elo);
        let mut size = 1.0;
        loop {
            let next: Vec<f64> = elo.iter().zip(&step).map(|(r, s)| r + size * s).collect();
            if objective(&next) > current {
                elo = next;
                break;
            }
            size /= 2.0;
            if size < 1e-6 {
                break 'newton inverse; // as good as f64 gets
            }
        }
    };

    // Draws make scores vary less than wins and losses alone would: the variance of one game is
    // p(1-p) - d/4 for a draw rate d. Taken per pair of nets, over all their matchups.
    let mut met: HashMap<(usize, usize), (u32, u32)> = HashMap::new();
    for m in matchups {
        let (draws, games) = met.entry((m.a.min(m.b), m.a.max(m.b))).or_default();
        *draws += m.draws;
        *games += m.games();
    }
    let mut score_variance = prior;
    for m in matchups {
        let p = expected(&elo, m);
        let (draws, games) = met[&(m.a.min(m.b), m.a.max(m.b))];
        // + 2: a few games are not enough to believe that every game is a draw
        let draw_rate = (draws as f64 / (games as f64 + 2.0)).min(2.0 * p.min(1.0 - p));
        let variance = p * (1.0 - p) - draw_rate / 4.0;
        add_game_weight(&mut score_variance, m, scale * scale * variance);
    }
    let covariance = product(&product(&inverse, &score_variance), &inverse);
    Ratings { elo, covariance }
}

/// Adds `weight` per game to the entries for the difference between the two nets of `m`.
fn add_game_weight(matrix: &mut [Vec<f64>], m: &Matchup, weight: f64) {
    let weight = weight * m.games() as f64;
    matrix[m.a][m.a] += weight;
    matrix[m.b][m.b] += weight;
    matrix[m.a][m.b] -= weight;
    matrix[m.b][m.a] -= weight;
}

/// Product of two square matrices, of which `b` is symmetric.
fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    a.iter()
        .map(|row| b.iter().map(|column| dot(row, column)).collect())
        .collect()
}

/// Inverse of a symmetric positive definite matrix (Gauss-Jordan, which needs no pivoting then).
fn inverse(mut m: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = m.len();
    for (i, row) in m.iter_mut().enumerate() {
        row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
    }
    for i in 0..n {
        let pivot = m[i][i];
        m[i].iter_mut().for_each(|x| *x /= pivot);
        let pivot_row = m[i].clone();
        for (j, row) in m.iter_mut().enumerate() {
            if j != i {
                let factor = row[i];
                row.iter_mut()
                    .zip(&pivot_row)
                    .for_each(|(x, p)| *x -= factor * p);
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// Sort key: digits compare as numbers, everything else as text.
fn number_order(name: &str) -> Vec<(u64, String)> {
    let mut key = vec![(0u64, String::new())];
    let mut in_number = false;
    for c in name.chars() {
        if let Some(digit) = c.to_digit(10) {
            if !in_number {
                key.push((0, String::new()));
            }
            let number = &mut key.last_mut().unwrap().0;
            *number = number.saturating_mul(10).saturating_add(digit as u64);
        } else {
            key.last_mut().unwrap().1.push(c);
        }
        in_number = c.is_ascii_digit();
    }
    key
}

/// What the games say about two nets.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gap {
    /// One is stronger.
    Clear,
    /// They are less than `MIN_ELO_GAP` apart.
    Small,
    /// Their ratings overlap.
    Unclear,
}

impl Ratings {
    fn compare(&self, i: usize, j: usize) -> Gap {
        let gap = (self.elo[i] - self.elo[j]).abs();
        if gap > self.margin_when_repeated(i, j) {
            Gap::Clear
        } else if gap + self.margin(i, j) < MIN_ELO_GAP {
            Gap::Small
        } else {
            Gap::Unclear
        }
    }

    /// Like `margin`, but right 95% of the time however often one looks. Playing until the gap
    /// exceeds `margin` would find a stronger net between equal ones sooner or later. (Confidence
    /// sequence by Robbins' normal mixture.)
    fn margin_when_repeated(&self, i: usize, j: usize) -> f64 {
        let variance = (self.margin(i, j) / 1.96).powi(2);
        let ratio = TYPICAL_ELO_GAP * TYPICAL_ELO_GAP / variance;
        (variance * (1.0 + 1.0 / ratio) * (2.0 * (1.0 / 0.05f64).ln() + ratio.ln_1p())).sqrt()
    }

    /// The Elo difference between two nets is known to within +/- this (95%).
    fn margin(&self, i: usize, j: usize) -> f64 {
        let c = &self.covariance;
        1.96 * (c[i][i] + c[j][j] - 2.0 * c[i][j]).max(0.0).sqrt()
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
    /// Elo relative to the best net still in the folder, and its 95% margin (half the width of the interval).
    elo: f64,
    margin: f64,
    games: u32,
    score: f64,
    /// Whether this net is clearly stronger than the next one.
    above_next: Option<Gap>,
}

/// Every net that has played, best first. The first `num_present` nets are still in the folder.
fn rows(matchups: &[Matchup], ratings: &Ratings, num_present: usize) -> Vec<Row> {
    let mut games = vec![0; ratings.elo.len()];
    let mut scores = vec![0.0; ratings.elo.len()];
    for m in matchups {
        games[m.a] += m.games();
        games[m.b] += m.games();
        scores[m.a] += m.score();
        scores[m.b] += m.games() as f64 - m.score();
    }
    let order: Vec<usize> = ranking(ratings)
        .into_iter()
        .filter(|&net| games[net] > 0)
        .collect();
    let best = order
        .iter()
        .copied()
        .find(|&net| net < num_present)
        .or(order.first().copied())
        .unwrap_or(0);
    order
        .iter()
        .enumerate()
        .map(|(i, &net)| Row {
            net,
            elo: ratings.elo[net] - ratings.elo[best],
            margin: ratings.margin(best, net),
            games: games[net],
            score: scores[net] / games[net] as f64,
            above_next: order.get(i + 1).map(|&next| ratings.compare(net, next)),
        })
        .collect()
}

fn ranking_table(
    names: &[String],
    matchups: &[Matchup],
    ratings: &Ratings,
    num_present: usize,
) -> String {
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
    for (i, row) in rows(matchups, ratings, num_present).iter().enumerate() {
        let above = match row.above_next {
            Some(Gap::Clear) => "yes".to_string(),
            Some(Gap::Small) => format!("no, less than {MIN_ELO_GAP} apart"),
            Some(Gap::Unclear) => "not yet".to_string(),
            None => String::new(),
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

fn ranking_csv(
    names: &[String],
    matchups: &[Matchup],
    ratings: &Ratings,
    num_present: usize,
) -> String {
    let mut csv = "rank,net,elo,margin95,games,score\n".to_string();
    for (i, row) in rows(matchups, ratings, num_present).iter().enumerate() {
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

/// Openings per matchup in a round of `num_matchups`, enough for at least `GAMES_AT_ONCE` games.
fn openings_per_matchup(num_matchups: usize) -> usize {
    MIN_OPENINGS_PER_MATCHUP.max(GAMES_AT_ONCE.div_ceil(2 * num_matchups))
}

/// Prints what happened since the last line, every `PROGRESS_INTERVAL`.
struct Progress {
    last: Instant,
    totals: [u64; 3],
}

impl Progress {
    fn new() -> Self {
        Progress {
            last: Instant::now(),
            totals: Self::totals(),
        }
    }

    fn totals() -> [u64; 3] {
        [&EVALUATIONS, &BATCHES, &MOVES].map(|total| total.load(Relaxed))
    }

    fn time_left(&self) -> Duration {
        PROGRESS_INTERVAL.saturating_sub(self.last.elapsed())
    }

    fn print_if_due(&mut self, games_done: usize, num_games: usize) {
        if !self.time_left().is_zero() {
            return;
        }
        let seconds = self.last.elapsed().as_secs_f64();
        let now = Self::totals();
        let [evaluations, batches, moves] = [0, 1, 2].map(|i| (now[i] - self.totals[i]) as f64);
        println!(
            "{games_done}/{num_games} games, {:.0} moves/s, {:.0} evals/s, mean batch {:.0}",
            moves / seconds,
            evaluations / seconds,
            evaluations / batches.max(1.0)
        );
        self.last = Instant::now();
        self.totals = now;
    }
}

/// Loads the nets and starts the threads that evaluate positions. Returns where to send the
/// positions for each net.
fn start_evaluators(paths: &[PathBuf]) -> Vec<Sender<Packet>> {
    let (senders, receivers): (Vec<_>, Vec<_>) =
        paths.iter().map(|_| flume::unbounded::<Packet>()).unzip();
    for evaluator in 0..NUM_EVALUATORS {
        let share = |i: usize| i % NUM_EVALUATORS == evaluator;
        let paths: Vec<PathBuf> = (0..paths.len())
            .filter(|&i| share(i))
            .map(|i| paths[i].clone())
            .collect();
        let queues: Vec<Receiver<Packet>> = (0..receivers.len())
            .filter(|&i| share(i))
            .map(|i| receivers[i].clone())
            .collect();
        thread::spawn(move || evaluator_main(&paths, &queues));
    }
    senders
}

/// Evaluates the positions in `queues`, one queue per net.
fn evaluator_main(paths: &[PathBuf], queues: &[Receiver<Packet>]) {
    let nets: Vec<Net> = paths
        .iter()
        .map(|path| Net::new_with_device_id(&path.to_string_lossy(), 0))
        .collect();
    let Some(first) = nets.first() else { return };
    let mut buffers = BatchBuffers::new(MAX_BATCH_SIZE, first.device);
    let mut half_precision: Vec<Option<bool>> = vec![None; nets.len()];

    while let Some((net, packets)) = next_batch(queues, MAX_BATCH_SIZE) {
        let mut inputs = Vec::with_capacity(packets.len());
        let mut replies = Vec::with_capacity(packets.len());
        for packet in packets {
            inputs.push(packet.job);
            replies.push((packet.resender, packet.id));
        }
        let half = *half_precision[net]
            .get_or_insert_with(|| half_precision_is_safe(&nets[net], &mut buffers, &inputs));
        let (value, policy) =
            evaluate(buffers.fill_input(&inputs), &nets[net], half).expect("Evaluation failed");
        let (value, policy) = buffers.read_outputs(&value, &policy, inputs.len());
        let value_rows = value.chunks_exact(value.len() / inputs.len());
        let policy_rows = policy.chunks_exact(policy.len() / inputs.len());
        for ((value, policy), (resender, id)) in value_rows.zip(policy_rows).zip(replies) {
            let packet = (value.to_vec(), policy.to_vec());
            let reply = ReturnMessage::ReturnMessage(Ok(ReturnPacket { packet, id }));
            resender.send(reply).expect("a game stopped early");
        }
        EVALUATIONS.fetch_add(inputs.len() as u64, Relaxed);
        BATCHES.fetch_add(1, Relaxed);
    }
}

/// Takes up to `max_batch_size` requests from the longest queue, or waits for one if all are empty.
/// Requests that wait do not get lost: games stop until they are answered, so the other queues dry
/// up and a queue that was passed over becomes the longest. Returns `None` once nothing can arrive.
fn next_batch<T>(queues: &[Receiver<T>], max_batch_size: usize) -> Option<(usize, Vec<T>)> {
    let (longest, queue) = queues.iter().enumerate().max_by_key(|(_, q)| q.len())?;
    let (net, first) = match queue.try_recv() {
        Ok(request) => (longest, request),
        Err(_) => {
            let mut open: Vec<usize> = (0..queues.len()).collect();
            loop {
                if open.is_empty() {
                    return None;
                }
                let selector = open.iter().fold(Selector::new(), |selector, &net| {
                    selector.recv(&queues[net], move |request| (net, request.ok()))
                });
                match selector.wait() {
                    (net, Some(request)) => break (net, request),
                    (closed, None) => open.retain(|&net| net != closed),
                }
            }
        }
    };
    let mut batch = vec![first];
    batch.extend(queues[net].try_iter().take(max_batch_size - 1));
    Some((net, batch))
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
        MOVES.fetch_add(1, Relaxed);
    }
    bs.winner()
        .map(|colour| (colour == Color::White) == engine0_white)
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
    use rand::Rng;
    use tzrust::elo::elo_wld;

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

    #[test]
    fn a_batch_comes_from_the_longest_queue() {
        let (senders, queues): (Vec<_>, Vec<_>) = (0..3).map(|_| flume::unbounded()).unzip();
        for (net, count) in [(0, 2), (1, 5), (2, 3)] {
            (0..count).for_each(|i| senders[net].send(10 * net + i).unwrap());
        }
        assert_eq!(next_batch(&queues, 4), Some((1, vec![10, 11, 12, 13])));
        assert_eq!(next_batch(&queues, 4), Some((2, vec![20, 21, 22])));
        assert_eq!(next_batch(&queues, 4), Some((0, vec![0, 1])));
        assert_eq!(next_batch(&queues, 4), Some((1, vec![14])));
    }

    #[test]
    fn an_idle_evaluator_waits_for_any_queue_and_ends_with_the_senders() {
        let (mut senders, queues): (Vec<_>, Vec<_>) = (0..3).map(|_| flume::unbounded()).unzip();
        senders.remove(0); // a closed queue must not end the wait for the others
        let sender = senders.pop().unwrap();
        drop(senders);
        let late = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            sender.send(7).unwrap();
        });
        assert_eq!(next_batch(&queues, 4), Some((2, vec![7])));
        late.join().unwrap();
        assert_eq!(next_batch::<i32>(&queues, 4), None);
    }

    #[test]
    fn small_folders_play_enough_games_to_fill_the_gpu() {
        assert_eq!(openings_per_matchup(482), 20); // 87 nets
        assert_eq!(openings_per_matchup(1), GAMES_AT_ONCE / 2);
        assert!(openings_per_matchup(3) * 2 * 3 >= GAMES_AT_ONCE);
    }

    #[test]
    fn plays_on_with_the_neighbours_that_overlap() {
        // his run of 2026-12-29: 0, -48 and -57 Elo, 2052 games per pair
        let played = [
            matchup(0, 1, 700, 417, 935),
            matchup(0, 2, 720, 395, 937),
            matchup(1, 2, 560, 510, 982),
        ];
        let ratings = fit(3, &played);
        assert_eq!(ratings.compare(0, 1), Gap::Clear);
        assert_eq!(next_round(3, &played, &ratings, 34_700), [(1, 2)]);
        // all openings played
        assert!(next_round(3, &played, &ratings, 1026).is_empty());
        // a new net first plays the usual matchups
        assert!(next_round(4, &played, &fit(4, &played), 34_700).len() > 2);
    }

    #[test]
    fn stops_when_all_neighbours_are_settled() {
        let clear = [matchup(0, 1, 6000, 4000, 0), matchup(1, 2, 6000, 4000, 0)];
        assert!(next_round(3, &clear, &fit(3, &clear), 34_700).is_empty());
        // equal nets: a tie once the difference is surely below 5 Elo, not before
        let few = [matchup(1, 0, 300, 300, 400)];
        assert_eq!(fit(2, &few).compare(0, 1), Gap::Unclear);
        let many = [matchup(1, 0, 9000, 9000, 12_000)];
        assert_eq!(fit(2, &many).compare(0, 1), Gap::Small);
        assert!(next_round(2, &many, &fit(2, &many), 34_700).is_empty());
    }

    #[test]
    fn a_deleted_net_between_two_others_does_not_count() {
        // ranking 0, 2, 1, and 2 is gone and close to both
        let played = [matchup(0, 1, 6000, 4000, 0), matchup(0, 2, 11, 10, 0)];
        let ratings = fit(3, &played);
        assert!(ratings.elo[2] > ratings.elo[1]);
        assert_eq!(neighbours(2, &ratings), [(0, 1)]);
        assert!(next_round(2, &played, &ratings, 34_700).is_empty());
    }

    #[test]
    fn openings_are_counted_for_both_orders() {
        let played = [
            matchup(0, 1, 10, 5, 5),
            matchup(1, 0, 20, 10, 10),
            matchup(1, 2, 9, 0, 1),
        ];
        assert_eq!(openings_used(0, 1, &played), 30);
        assert_eq!(openings_used(0, 2, &played), 0);
    }

    /// Plays rounds between nets `gap` Elo apart until they are settled; returns the final verdict
    /// and whether the right net was ahead.
    fn simulate(gap: f64, rng: &mut StdRng) -> (Gap, bool) {
        let mut games = matchup(0, 1, 0, 0, 0);
        loop {
            // 40% draws
            let score = 1.0 / (1.0 + 10f64.powf(-gap / 400.0));
            for _ in 0..2048 {
                let x: f64 = rng.gen();
                if x < score - 0.2 {
                    games.wins += 1;
                } else if x < score + 0.2 {
                    games.draws += 1;
                } else {
                    games.losses += 1;
                }
            }
            let ratings = fit(2, &[games]);
            let verdict = ratings.compare(0, 1);
            if verdict != Gap::Unclear || games.games() > 69_000 {
                return (verdict, ratings.elo[0] > ratings.elo[1]);
            }
        }
    }

    #[test]
    fn equal_nets_are_rarely_called_different_and_real_gaps_are_found() {
        let mut rng = StdRng::seed_from_u64(1);
        let equal: Vec<_> = (0..300).map(|_| simulate(0.0, &mut rng).0).collect();
        let wrong = equal
            .iter()
            .filter(|&&verdict| verdict == Gap::Clear)
            .count();
        println!("equal nets called different: {wrong} of 300");
        assert!(wrong <= 15, "{wrong}");
        let right = (0..100)
            .filter(|_| simulate(10.0, &mut rng) == (Gap::Clear, true))
            .count();
        println!("10 Elo found: {right} of 100");
        assert!(right >= 95, "{right}");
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
            "lichess_net_12_34.pt",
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
        let rows = rows(&games, &ratings, 4);
        assert_eq!(rows.iter().map(|r| r.net).collect::<Vec<_>>(), [2, 1, 0]);
        assert_eq!((rows[0].elo, rows[0].margin), (0.0, 0.0));
        assert!(rows[1].elo < 0.0);
        assert!(close(rows[1].margin, ratings.margin(2, 1), 1e-9));
        assert_eq!(rows[0].above_next, Some(Gap::Unclear)); // 21-20
        assert_eq!(rows[1].above_next, Some(Gap::Clear)); // 750-250
        assert_eq!(rows[2].above_next, None);
        assert_eq!((rows[1].games, rows[2].games), (1041, 1000));
        assert!(close(rows[2].score, 0.25, 1e-9));
        assert_eq!(
            ranking_table(&names, &games, &ratings, 4).lines().count(),
            4
        );
        assert_eq!(ranking_csv(&names, &games, &ratings, 4).lines().count(), 4);
    }

    #[test]
    fn draws_narrow_the_margin_as_in_enginetest() {
        for (wins, losses, draws) in [(60, 20, 320), (300, 200, 1500), (75, 25, 0), (120, 90, 190)]
        {
            let margin = fit(2, &[matchup(0, 1, wins, losses, draws)]).margin(0, 1);
            let (low, _, high) = elo_wld(wins, losses, draws);
            let expected = (high - low) / 2.0;
            assert!(
                close(margin, expected, expected * 0.05),
                "{margin} {expected}"
            );
        }
        // too few games to believe a draw rate of 100%
        assert!(fit(2, &[matchup(0, 1, 0, 0, 4)]).margin(0, 1) > 100.0);
        // one-sided results must not look certain
        assert!(fit(2, &[matchup(0, 1, 40, 0, 0)]).margin(0, 1) > 200.0);
    }

    #[test]
    fn a_deleted_net_is_not_the_reference() {
        // net 2 is gone; it was the best, over few games
        let games = [matchup(0, 1, 2600, 2400, 0), matchup(2, 0, 25, 15, 0)];
        let ratings = fit(3, &games);
        let table = rows(&games, &ratings, 2);
        assert_eq!(table.iter().map(|r| r.net).collect::<Vec<_>>(), [2, 0, 1]);
        assert!(table[0].elo > 0.0);
        assert_eq!((table[1].elo, table[1].margin), (0.0, 0.0));
        assert!(table[2].margin < 12.0, "{}", table[2].margin);

        // nor is a net without games: net 1 has none, and its Elo of 0 is above net 0's
        let games = [matchup(2, 0, 30, 10, 0)];
        let table = rows(&games, &fit(3, &games), 2);
        assert_eq!((table[1].net, table[1].elo), (0, 0.0));
    }

    #[test]
    fn a_half_written_line_is_dropped_and_does_not_spoil_the_next() {
        let path = env::temp_dir().join(format!("folderenginetest_{}.csv", process::id()));
        let _ = fs::remove_file(&path);
        append(&path, "a.pt,b.pt,1,2,3\n").unwrap();
        fs::write(&path, "a.pt,b.pt,1,2,3\na.pt,b.pt,5,5,3").unwrap(); // was 5,5,30
        let mut names = Vec::new();
        assert_eq!(
            parse_games(&fs::read_to_string(&path).unwrap(), &mut names).len(),
            1
        );
        append(&path, "a.pt,b.pt,4,5,6\n").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(text, "a.pt,b.pt,1,2,3\na.pt,b.pt,4,5,6\n");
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
