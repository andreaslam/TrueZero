use crate::{
    boardmanager::BoardStack, cache::CacheEntryKey, dataformat::ZeroEvaluationAbs, debug_print,
    executor::Packet, mcts_trainer::Tree, settings::SearchSettings, uci::UCIMsg,
};
use cozy_chess::Move;
use flume::{Receiver, Sender, TryRecvError};
use lru::LruCache;
use std::time::Instant;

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

/// stub
pub struct TimeLimit {
    pub start: Instant,
    pub budget: std::time::Duration,
    pub stop_early: bool,
}

/// stub
pub fn leaves_in_flight(_visits: u32, max: usize) -> usize {
    max
}

/// stub
pub async fn get_move_timed(
    bs: BoardStack,
    tensor_exe_send: Sender<Packet>,
    mut settings: SearchSettings,
    _limit: Option<TimeLimit>,
    stop_signal: Option<Receiver<UCIMsg>>,
    cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
) -> (
    Move,
    ZeroEvaluationAbs,
    Option<Vec<usize>>,
    ZeroEvaluationAbs,
    u32,
) {
    settings.max_nodes = Some(1);
    get_move(bs, tensor_exe_send, settings, stop_signal, cache).await
}
