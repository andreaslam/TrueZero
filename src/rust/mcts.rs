use crate::{
    boardmanager::BoardStack, cache::CacheEntryKey, dataformat::ZeroEvaluationAbs, debug_print,
    executor::Packet, mcts_trainer::Tree, settings::SearchSettings, uci::UCIMsg,
};
use cozy_chess::Move;
use flume::{Receiver, Sender, TryRecvError};
use lru::LruCache;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

pub async fn get_move(
    bs: BoardStack,
    tensor_exe_send: Sender<Packet>,
    settings: SearchSettings,
    stop_signal: Option<Receiver<UCIMsg>>,
    cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
) -> (
    Move,
    ZeroEvaluationAbs,
    Option<Vec<usize>>,
    ZeroEvaluationAbs,
    u32,
) {
    let sw = Instant::now();
    debug_print!("Debug: Start of get_move function");

    let mut tree = Tree::new(bs, settings);
    debug_print!("Debug: Tree initialized");

    if tree.board.is_terminal() {
        panic!("No valid move!/Board is already game over!");
    }
    match settings.max_nodes {
        Some(max_nodes) => {
            let min_visits_for_policy = 1;
            let target_visits = (max_nodes as u32).max(min_visits_for_policy);
            while tree.nodes[0].visits < target_visits {
                debug_print!("step {}", tree.nodes[0].visits);
                match stop_signal {
                    Some(ref signal) => match signal.try_recv() {
                        Ok(_) => {
                            if tree.nodes[0].visits < min_visits_for_policy {
                                debug_print!("Debug: Insufficient search to produce output");
                                tree.step(&tensor_exe_send, sw, 0, cache).await;
                            } else {
                                debug_print!("Debug: Stop signal received, breaking loop");
                                break;
                            }
                        }
                        Err(TryRecvError::Empty) => {
                            debug_print!("Debug: No stop signal, stepping tree");
                            tree.step(&tensor_exe_send, sw, 0, cache).await;
                        }
                        Err(TryRecvError::Disconnected) => {
                            if tree.nodes[0].visits < min_visits_for_policy {
                                tree.step(&tensor_exe_send, sw, 0, cache).await;
                            } else {
                                debug_print!("Debug: Stop signal disconnected, breaking loop");
                                break;
                            }
                        }
                    },
                    None => {
                        tree.step(&tensor_exe_send, sw, 0, cache).await;
                    }
                }
            }
        }
        None => {
            // go infinite/infinite search
            let min_visits_for_policy = 2;

            loop {
                debug_print!("step {}", tree.nodes[0].visits);
                match stop_signal {
                    Some(ref signal) => match signal.try_recv() {
                        Ok(_) => {
                            if tree.nodes[0].visits < min_visits_for_policy {
                                debug_print!("Debug: Insufficient search to produce output");
                                tree.step(&tensor_exe_send, sw, 0, cache).await;
                            } else {
                                debug_print!("Debug: Stop signal received, breaking loop");
                                break;
                            }
                        }
                        Err(TryRecvError::Empty) => {
                            debug_print!("Debug: No stop signal, stepping tree");
                            tree.step(&tensor_exe_send, sw, 0, cache).await;
                        }
                        Err(TryRecvError::Disconnected) => {
                            if tree.nodes[0].visits < min_visits_for_policy {
                                tree.step(&tensor_exe_send, sw, 0, cache).await;
                            } else {
                                debug_print!("Debug: Stop signal disconnected, breaking loop");
                                break;
                            }
                        }
                    },
                    None => {
                        tree.step(&tensor_exe_send, sw, 0, cache).await;
                    }
                }
            }
        }
    }
    search_result(tree)
}

/// When a search on a clock has to end.
#[derive(Clone, Copy, Debug)]
pub struct TimeLimit {
    /// When our clock started to run for this move.
    pub start: Instant,
    pub budget: Duration,
    /// Also end when the result is settled: one legal move, or no other move can catch up.
    pub stop_early: bool,
}

/// Leaves a search gathers at once, at most, while its tree is small.
const MIN_LEAVES: usize = 8;
/// Above that, one leaf in flight for every this many visits made.
///
/// Measured with the KZero net on 90 positions, 800 visits each, against a 1600-visit search: 1 in
/// 16 chose moves as good as one leaf at a time in 48 steps instead of 800; 1 in 8, 1 in 4 and a
/// fixed 64 or 256 chose worse ones.
const VISITS_PER_LEAF: u32 = 16;

/// Leaves to gather in the next step of a search with `visits` visits, up to `max`.
///
/// Leaves in flight are chosen without knowing each other's values. A few hundred of them make no
/// difference to a tree of thousands of visits, but would spread a small tree over bad moves. So
/// the number grows with the tree, which still doubles the tree about every 12 steps.
pub fn leaves_in_flight(visits: u32, max: usize) -> usize {
    ((visits / VISITS_PER_LEAF) as usize).max(MIN_LEAVES).min(max)
}

/// Expected time of the next step with `leaves` leaves: the median of the last steps that used the
/// network, so that one slow step does not end the search. `None` if there was none yet.
fn expected_step(network_steps: &VecDeque<(Duration, usize)>, leaves: usize) -> Option<Duration> {
    let mut times: Vec<Duration> = network_steps
        .iter()
        .map(|&(time, n)| time * leaves as u32 / n as u32)
        .collect();
    times.sort();
    times.get(times.len() / 2).copied()
}

/// Whether the most visited move stays the most visited one even if all of the next `visits_left`
/// visits go to the second.
fn is_settled(tree: &Tree, visits_left: f64) -> bool {
    let (mut first, mut second) = (0, 0);
    for child in tree.nodes[0].children.clone() {
        let visits = tree.nodes[child].visits;
        if visits > first {
            (first, second) = (visits, first);
        } else if visits > second {
            second = visits;
        }
    }
    (first - second) as f64 > visits_left
}

/// [`get_move`] for games: ends when `limit` says so (or at `settings.max_nodes`, or on a stop
/// signal), and gathers up to `settings.batch_size` leaves at once, fewer while the tree is small
/// ([`leaves_in_flight`]).
pub async fn get_move_timed(
    bs: BoardStack,
    tensor_exe_send: Sender<Packet>,
    settings: SearchSettings,
    limit: Option<TimeLimit>,
    stop_signal: Option<Receiver<UCIMsg>>,
    cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
) -> (
    Move,
    ZeroEvaluationAbs,
    Option<Vec<usize>>,
    ZeroEvaluationAbs,
    u32,
) {
    let sw = Instant::now();
    let mut tree = Tree::new(bs, settings);
    if tree.board.is_terminal() {
        panic!("No valid move!/Board is already game over!");
    }
    let max_leaves = settings.batch_size.max(1);
    let max_visits = settings.max_nodes.map_or(u32::MAX, |n| n.min(u32::MAX as u128) as u32);
    // the last steps that used the network, each with its number of leaves
    let mut network_steps: VecDeque<(Duration, usize)> = VecDeque::new();
    let mut last_step = Duration::ZERO;

    // without one visit there is no move to play
    while tree.nodes[0].visits < max_visits.max(1) {
        let visits = tree.nodes[0].visits;
        let leaves = leaves_in_flight(visits, max_leaves);
        if visits > 0 {
            if stop_signal.as_ref().is_some_and(|signal| signal.try_recv().is_ok()) {
                break;
            }
            if let Some(limit) = &limit {
                // a step cannot be interrupted, so only start one that should end in time
                let left = limit.budget.saturating_sub(limit.start.elapsed());
                let next_step = expected_step(&network_steps, leaves);
                if left <= next_step.unwrap_or_default() {
                    break;
                }
                // a step answered from the cache is much faster, so allow for more of those
                let step = last_step.min(next_step.unwrap_or_default());
                let steps_left = left.as_secs_f64() / step.as_secs_f64().max(1e-6);
                let visits_left =
                    (steps_left.ceil() * max_leaves as f64).min((max_visits - visits) as f64);
                let forced = tree.nodes[0].children.len() == 1;
                if limit.stop_early && (forced || is_settled(&tree, visits_left)) {
                    break;
                }
            }
        }
        tree.virtual_leaves = leaves;
        let step_start = Instant::now();
        let stats = tree.step(&tensor_exe_send, sw, 0, cache).await;
        last_step = step_start.elapsed();
        if stats.evaluated > 0 {
            network_steps.push_back((last_step, leaves));
            if network_steps.len() > 3 {
                network_steps.pop_front();
            }
        }
    }
    search_result(tree)
}

/// The move to play after a search, and what the search found.
fn search_result(tree: Tree) -> (
    Move,
    ZeroEvaluationAbs,
    Option<Vec<usize>>,
    ZeroEvaluationAbs,
    u32,
) {
    let mut child_visits: Vec<u32> = Vec::new();

    for child in tree.nodes[0].children.clone() {
        child_visits.push(tree.nodes[child].visits);
    }

    let all_same_visits = child_visits.iter().all(|&x| x == child_visits[0]);

    let best_move_node = if !all_same_visits {
        // if visits to nodes are the same eg max_nodes=1
        tree.nodes[0]
            .children
            .clone()
            .max_by_key(|&n| tree.nodes[n].visits)
            .expect("Error")
    } else {
        tree.nodes[0]
            .children
            .clone()
            .max_by(|a, b| {
                let a_node = &tree.nodes[*a];
                let b_node = &tree.nodes[*b];
                let a_policy = a_node.policy;
                let b_policy = b_node.policy;
                a_policy.partial_cmp(&b_policy).unwrap()
            })
            .expect("Error")
    };
    let best_move = tree.nodes[best_move_node].mv;
    let mut total_visits_list = Vec::new();
    debug_print!("{}", &format!("{:#}", best_move.unwrap()));
    for child in tree.nodes[0].children.clone() {
        total_visits_list.push(tree.nodes[child].visits);
        debug_print!("{}", tree.display_node(child));
    }

    debug_print!("{}", &tree.display_node(0));
    let total_visits: u32 = total_visits_list.iter().sum();

    let mut pi: Vec<f32> = Vec::new();

    debug_print!("{}", &format!("{:?}", &total_visits_list));

    for &t in &total_visits_list {
        let prob = t as f32 / total_visits as f32;
        pi.push(prob);
    }

    debug_print!("{}", &format!("{:?}", &pi));
    debug_print!("{}", &format!("{}", best_move.expect("Error")));
    debug_print!("{}", &format!("best move: {}", best_move.expect("Error")));

    for _child in tree.nodes[0].children.clone() {
        debug_print!("{}", &tree.display_node(_child));
    }

    let mut all_tree_pol = Vec::new();

    for child in tree.nodes[0].clone().children {
        all_tree_pol.push(tree.nodes[child].policy);
    }

    let net_evaluation = ZeroEvaluationAbs {
        // network evaluation, NOT search/empirical data
        values: tree.nodes[0].net_evaluation,
        policy: tree.root_net_policy.expect("root network policy missing"),
    };
    let search_data = ZeroEvaluationAbs {
        // search data
        values: tree.nodes[0].total_evaluation,
        policy: pi,
    }
    .get_average(tree.nodes[0].visits);

    debug_print!("Debug: Tree search completed");

    (
        best_move.expect("Error"),
        net_evaluation,
        tree.nodes[0].clone().move_idx,
        search_data,
        tree.nodes[0].visits,
    )
}
