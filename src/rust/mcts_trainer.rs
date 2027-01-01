use crate::{
    boardmanager::BoardStack,
    cache::CacheEntryKey,
    dataformat::{ZeroEvaluationAbs, ZeroValuesAbs, ZeroValuesPov},
    debug_print,
    decoder::{board_input, extract_policy, process_board_output},
    dirichlet::StableDirichlet,
    executor::{Packet, ReturnMessage},
    mvs::get_contents,
    settings::SearchSettings,
    uci::{check_castling_move_on_output, eval_in_cp},
    utils::TimeStampDebugger,
};
use cozy_chess::{Color, GameStatus, Move};
use flume::{Receiver, Sender, TryRecvError};
use lru::LruCache;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{
    cmp::{max, min},
    fmt,
    ops::Range,
    time::Instant,
};
use tch::{
    maybe_init_cuda,
    utils::{has_cuda, has_mps},
    CModule, Cuda, Device,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TypeRequest {
    TrainerSearch(Option<ExpansionType>),
    NonTrainerSearch,
    SyntheticSearch,
    UCISearch,
    VisualiserMode,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpansionType {
    PolicyExpansion,
    RandomExpansion,
}

#[derive(Clone, Copy, Debug, PartialEq)]

pub enum EvalMode {
    Wdl,   // use wdl
    Value, // use value itself (1 value)
}

pub struct Net {
    pub net: CModule,
    pub device: Device,
}

/// Device for every network: "auto" (CUDA, then MPS, then CPU), "cpu", "cuda" or "mps".
pub const DEVICE: &str = "auto";

fn requested_device(id: Option<usize>) -> Device {
    maybe_init_cuda();
    match DEVICE {
        "cpu" => Device::Cpu,
        "cuda" => {
            if !has_cuda() {
                panic!("DEVICE = \"cuda\" was requested, but CUDA is unavailable");
            }
            Device::Cuda(id.unwrap_or(0))
        }
        "mps" => {
            if !has_mps() {
                panic!("DEVICE = \"mps\" was requested, but MPS is unavailable");
            }
            Device::Mps
        }
        "auto" => {
            if has_cuda() {
                Device::Cuda(id.unwrap_or(0))
            } else if has_mps() {
                Device::Mps
            } else {
                Device::Cpu
            }
        }
        value => panic!("Unsupported DEVICE = {value:?}; use auto, cpu, cuda, or mps"),
    }
}

impl Net {
    /// creates a new `Net` instance by loading a model from the specified path
    pub fn new(path: &str) -> Self {
        Self::load(&NetSource::Path(path.to_string()), None)
    }
    /// creates a new `Net` instance with a specified device ID (supports only CUDA)
    pub fn new_with_device_id(path: &str, id: usize) -> Self {
        Self::load(&NetSource::Path(path.to_string()), Some(id))
    }
    /// loads a `Net` from a file or from bytes compiled into the binary.
    /// `id` selects the CUDA device (`None` for the default device).
    pub fn load(source: &NetSource, id: Option<usize>) -> Self {
        let device = Self::device_for(id);
        let mut net = match source {
            NetSource::Path(path) => tch::CModule::load_on_device(path, device),
            NetSource::Embedded(bytes) => {
                tch::CModule::load_data_on_device(&mut std::io::Cursor::new(*bytes), device)
            }
        }
        .unwrap_or_else(|e| panic!("failed to load network {source}: {e}"));
        net.set_eval();
        Self { net, device }
    }
    /// Whether the trainer folded BatchNorm into the convolutions (`serialise_net_for_play` in
    /// client.py). Folding turns every weight into a constant, so no named parameters are left.
    pub fn batch_norm_folded(&self) -> bool {
        self.net.named_parameters().is_ok_and(|p| p.is_empty())
    }
    /// Whether the net holds a half-precision copy of itself, which half-precision input selects
    /// (`with_half_precision` in client.py).
    pub fn has_half(&self) -> bool {
        self.net.method_is::<tch::IValue>("has_half", &[]).is_ok()
    }
    fn device_for(id: Option<usize>) -> Device {
        let Some(id) = id else {
            return requested_device(None);
        };
        let device = requested_device(Some(id));
        let device = if let Device::Cuda(device_id) = device {
            let id = if Cuda::device_count() <= (device_id as i64) {
                0
            } else {
                device_id
            };
            Device::Cuda(id)
        } else {
            device
        };
        device
    }
}

/// Where a network comes from: a TorchScript file on disk, or one compiled into the
/// binary with `include_bytes!` (see `ucimain`), so the binary needs no net file.
#[derive(Clone, Debug)]
pub enum NetSource {
    Path(String),
    Embedded(&'static [u8]),
}

impl From<String> for NetSource {
    fn from(path: String) -> Self {
        NetSource::Path(path)
    }
}

impl From<&str> for NetSource {
    fn from(path: &str) -> Self {
        NetSource::Path(path.to_string())
    }
}

impl std::fmt::Display for NetSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetSource::Path(path) => write!(f, "{path}"),
            NetSource::Embedded(bytes) => write!(f, "<embedded, {} bytes>", bytes.len()),
        }
    }
}

/// What one `Tree::step` did: `descents` selections, of which `collisions` reached a leaf
/// already pending in the same step and were dropped. Each other descent adds one real visit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepStats {
    pub descents: usize,
    pub collisions: usize,
}

#[derive(Debug)]
pub struct Tree {
    pub board: BoardStack,
    pub nodes: Vec<Node>, // this is where all the `Nodes` are stored, as opposed to storing them individually in `Node.children`
    pub settings: SearchSettings,
    pub pv: String,
    pub root_net_policy: Option<Vec<f32>>,
    /// leaves gathered per `step` (virtual-loss leaf batching); 1 is plain sequential MCTS.
    /// Set from `SearchSettings::batch_size` by `Tree::new`.
    pub virtual_leaves: usize,
}

/// Default `SearchSettings::batch_size`, used by every search except UCI, which sets it from
/// the `Threads` option. Leaves each search gathers per `Tree::step` before waiting for their evaluations
/// (virtual-loss leaf batching). 1 is plain sequential MCTS. Must be at least 1.
pub const VIRTUAL_LEAVES: usize = 8;

/// name of the current generator thread, used to check each evaluation comes back to its sender
fn generator_thread_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unnamed-generator")
        .to_owned()
}

impl Tree {
    /// creates a new `Tree` instance with a given board state and search settings
    pub fn new(board: BoardStack, settings: SearchSettings) -> Tree {
        let root_node = Node::new(0.0, None, None);
        let mut container: Vec<Node> = Vec::new();
        container.push(root_node);
        let pv = String::new();
        Tree {
            board,
            nodes: container,
            settings,
            pv,
            root_net_policy: None,
            virtual_leaves: settings.batch_size.max(1),
        }
    }

    /// executes one round of MCTS: up to `virtual_leaves` descents (selection), then one
    /// network evaluation per new leaf, expansion and backpropagation.
    ///
    /// With `virtual_leaves == 1` this is plain sequential MCTS. With k > 1 each descent adds a
    /// virtual visit along its path, so the next descent sees the pending leaf as a loss for the
    /// side that chose it and tends to pick a different leaf (Lc0/kZero leaf batching). All
    /// pending leaves of the round are sent to the executor together, so one game keeps up to k
    /// evaluations in flight. Every round makes at least one real visit: the first descent
    /// starts with no virtual visits anywhere, so it can never be a collision.
    pub async fn step(
        &mut self,
        tensor_exe_send: &Sender<Packet>, // sender to send tensors to `executor.rs`, which gathers MCTS simulations to execute in a batch
        sw: Instant,                      // timer for UCI
        id: usize,                        // unique ID assigned to each thread for debugging
        cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
    ) -> StepStats {
        let thread_name = format!("generator-{}", id);
        let mut stats = StepStats::default();
        let step_debugger = TimeStampDebugger::create_debug();

        // never search past the node limit: a round of k descents could otherwise overshoot it
        let descents = match self.settings.max_nodes {
            Some(max_nodes) => {
                let left = (max_nodes as u64).saturating_sub(self.nodes[0].visits as u64);
                (self.virtual_leaves as u64).min(left).max(1) as usize
            }
            None => self.virtual_leaves,
        };

        let mut pending: Vec<(usize, BoardStack)> = Vec::new();
        let mut depths = (0, 0);

        for _ in 0..descents {
            let (selected_node, input_b, d) = self.select();
            depths = d;
            stats.descents += 1;

            if id % 512 == 0 {
                step_debugger.record("mcts select", &thread_name);
            }

            if input_b.is_terminal() {
                // terminal leaves need no evaluation: score and back up now
                self.score_terminal(selected_node, &input_b);
                self.backpropagate(selected_node);
                continue;
            }

            if self.nodes[selected_node].virtual_visits > 0 {
                // collision: this leaf is already waiting for its evaluation in this round.
                // Drop the descent (Lc0 style) rather than evaluate or count it twice.
                stats.collisions += 1;
                continue;
            }

            // check whether board position is in cache
            let cache_key = CacheEntryKey {
                hash: input_b.board().hash(),
                halfmove_clock: input_b.board().halfmove_clock(),
                repetitions: input_b.get_reps() as u8,
            };

            if let Some(packet) = cache.get(&cache_key) {
                // retrieve non-policy data
                let ct = self.nodes.len();
                self.nodes[selected_node].net_evaluation = packet.values;
                if selected_node == 0 {
                    self.root_net_policy = Some(packet.policy.clone());
                }
                // retrieve policy data and children

                let contents = get_contents(); // this extracts the mapping for policy nodes according to `mvs.rs`
                let (_, idx_li) = extract_policy(&input_b, contents); // filters the correct indices of policy nodes according to current board legal moves
                let mut legal_moves: Vec<Move> = Vec::new();
                input_b.board().generate_moves(|moves| {
                    legal_moves.extend(moves);
                    false
                });

                let mut counter = 0;

                for mv in legal_moves {
                    let pol = packet.policy[counter];
                    let new_child = Node::new(pol, Some(selected_node), Some(mv));
                    self.nodes.push(new_child); // push child to the tree Vec<Node>
                    counter += 1;
                }
                self.nodes[selected_node].children = ct..ct + counter; // push indices of `Node.children` (type `Range<usize>`)

                self.finish_expansion(selected_node, idx_li);
                self.backpropagate(selected_node);
                continue;
            }

            // needs a network evaluation: mark the path as pending
            self.add_virtual_visit(selected_node);
            pending.push((selected_node, input_b));
        }

        // encode every leaf before sending any, so the packets arrive close enough together for
        // the executor to evaluate them as one batch
        let (packets, receivers): (Vec<_>, Vec<_>) = pending
            .iter()
            .map(|(_, input_b)| Self::eval_request(input_b))
            .unzip();
        for packet in packets {
            tensor_exe_send.send_async(packet).await.unwrap();
        }

        for ((selected_node, input_b), receiver) in pending.into_iter().zip(receivers) {
            let idx_li = self
                .receive_and_expand(selected_node, &input_b, receiver, cache)
                .await;
            self.finish_expansion(selected_node, idx_li);
            self.remove_virtual_visit(selected_node);
            self.backpropagate(selected_node);
        }
        let (min_depth, max_depth) = depths;

        let backprop_debug = TimeStampDebugger::create_debug();
        if id % 512 == 0 {
            backprop_debug.record("backpropagation", &thread_name);
        }

        debug_print!("root node: {}", self.display_node(0));

        debug_print!("    all children:");
        for _child in self.nodes[0].children.clone() {
            debug_print!("        {}", &self.display_node(_child));
        }

        if let TypeRequest::UCISearch = self.settings.search_type {
            // UCI scores are from the side to move's point of view: use the root's search value
            // (the tree stores absolute values) rather than the latest leaf's network value.
            let root = &self.nodes[0];
            let root_rel = root
                .total_evaluation
                .to_relative(self.board.board().side_to_move());
            let root_q = match self.settings.wdl {
                EvalMode::Wdl => root_rel.wdl.w - root_rel.wdl.l,
                EvalMode::Value => root_rel.value,
            } / root.visits as f32;
            let cp_eval = eval_in_cp(root_q);
            let elapsed_ms = sw.elapsed().as_nanos() as f32 / 1e6;
            let nps = self.nodes[0].visits as f32 / (sw.elapsed().as_nanos() as f32 / 1e9_f32);
            let (pv, mate) = self.get_pv();
            let eval_string = {
                if mate {
                    let mut mate_score =
                        pv.split_whitespace().collect::<Vec<&str>>().len() as isize;
                    if cp_eval < 0.0 {
                        mate_score *= -1;
                    }
                    format!("mate {}", (mate_score as f32 / 2.0).ceil())
                } else {
                    format!(
                        "cp {}",
                        (cp_eval * 100.).round().max(-1000.).min(1000.) as i64,
                    )
                }
            };
            if self.pv != pv {
                println!(
                    "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                    min_depth,
                    max_depth,
                    eval_string,
                    self.nodes.len(),
                    nps as usize,
                    ((cache.len() as f32 / cache.cap().get() as f32) * 1000.0) as usize,
                    elapsed_ms as usize,
                    pv,
                );
                self.pv = pv;
            }
        }
        stats
    }

    /// policy temperature (and, at the root of a training search, Dirichlet noise) for a node
    /// whose children were just created, plus its policy-index list
    fn finish_expansion(&mut self, selected_node: usize, idx_li: Vec<usize>) {
        if selected_node != 0 {
            let mut sum = 0.0;

            for child in self.nodes[selected_node].children.clone() {
                self.nodes[child].policy = self.nodes[child]
                    .policy
                    .powf(self.settings.pst.children_pst);
                sum += self.nodes[child].policy;
            }

            for child in self.nodes[selected_node].children.clone() {
                self.nodes[child].policy /= sum;
            }
        }
        debug_assert!(self.nodes[selected_node]
            .children
            .clone()
            .all(|child| self.nodes[child].policy.is_finite()));
        self.nodes[selected_node].move_idx = Some(idx_li);
        if selected_node == 0 {
            // add policy softmax temperature and Dirichlet noise
            if let TypeRequest::TrainerSearch(_) = self.settings.search_type {
                let mut sum = 0.0;
                for child in self.nodes[0].children.clone() {
                    self.nodes[child].policy =
                        self.nodes[child].policy.powf(self.settings.pst.root_pst);
                    sum += self.nodes[child].policy;
                }
                for child in self.nodes[0].children.clone() {
                    self.nodes[child].policy /= sum;
                }
                let mut std_rng = StdRng::from_entropy();
                let distr = StableDirichlet::new(self.settings.alpha, self.nodes[0].children.len())
                    .expect("wrong params");
                let sample = std_rng.sample(distr);
                for child in self.nodes[0].children.clone() {
                    self.nodes[child].policy = (1.0 - self.settings.eps) * self.nodes[child].policy
                        + (self.settings.eps * sample[child - 1]);
                }
            }
        }
    }

    /// handle terminal nodes - value and WDL assignment
    fn score_terminal(&mut self, selected_node: usize, input_b: &BoardStack) {
        let wdl = match input_b.status() {
            GameStatus::Drawn => Wdl {
                w: 0.0,
                d: 1.0,
                l: 0.0,
            },
            GameStatus::Won => match !input_b.board().side_to_move() {
                Color::White => Wdl {
                    w: 1.0,
                    d: 0.0,
                    l: 0.0,
                },
                Color::Black => Wdl {
                    w: 0.0,
                    d: 0.0,
                    l: 1.0,
                },
            },
            GameStatus::Ongoing => {
                unreachable!()
            }
        };
        debug_print!("terminal! {:#} {:?}", input_b.board(), wdl);
        self.nodes[selected_node].net_evaluation.value = wdl.w - wdl.l;
        self.nodes[selected_node].net_evaluation.wdl = wdl;
        self.nodes[selected_node].net_evaluation.moves_left = 0.0;
    }

    /// adds one pending (virtual) visit to `node` and every ancestor up to the root: the same
    /// path that `backpropagate` will later walk
    pub fn add_virtual_visit(&mut self, node: usize) {
        let mut curr = Some(node);
        while let Some(current) = curr {
            self.nodes[current].virtual_visits += 1;
            curr = self.nodes[current].parent;
        }
    }

    /// undoes `add_virtual_visit(node)`
    pub fn remove_virtual_visit(&mut self, node: usize) {
        let mut curr = Some(node);
        while let Some(current) = curr {
            assert!(
                self.nodes[current].virtual_visits > 0,
                "virtual visit removed twice at node {current}"
            );
            self.nodes[current].virtual_visits -= 1;
            curr = self.nodes[current].parent;
        }
    }

    fn get_pv(&self) -> (String, bool) {
        let mut pv_nodes: Vec<usize> = vec![];
        let mut curr_node = 0;
        let mut terminal = false; // by default assume the pv has not reached mate
        let mut pv_board = self.board.clone();
        loop {
            if self.nodes[curr_node].children.is_empty() || pv_board.is_terminal() {
                if pv_board.status() == GameStatus::Won {
                    terminal = true;
                }
                break;
            }
            curr_node = self.nodes[curr_node]
                .children
                .clone()
                .max_by(|a, b| {
                    let a_node = &self.nodes[*a];
                    let b_node = &self.nodes[*b];
                    let a_visits = a_node.visits;
                    let b_visits = b_node.visits;

                    if a_visits == b_visits || self.nodes[curr_node].visits == 0 {
                        let a_policy = a_node.policy;
                        let b_policy = b_node.policy;
                        a_policy.partial_cmp(&b_policy).unwrap()
                    } else {
                        a_visits.partial_cmp(&b_visits).unwrap()
                    }
                })
                .expect("Error");
            pv_board.play(self.nodes[curr_node].mv.unwrap());
            pv_nodes.push(curr_node);
        }
        let mut pv_string: String = String::new();
        let mut pv_string_board = self.board.clone();
        if pv_nodes.is_empty() {
            (pv_string, terminal)
        } else {
            for item in pv_nodes {
                let pv_move =
                    check_castling_move_on_output(&pv_string_board, self.nodes[item].mv.unwrap());
                pv_string.push_str(&format!("{} ", pv_move));
                pv_string_board.play(self.nodes[item].mv.unwrap());
            }
            (pv_string, terminal)
        }
    }

    pub fn depth_range(&self, node: usize) -> (usize, usize) {
        if let TypeRequest::UCISearch = self.settings.search_type {
            match self.nodes[node].children.len() {
                0 => (0, 0),
                _ => {
                    let mut total_min = usize::MAX;
                    let mut total_max = usize::MIN;

                    for child in self.nodes[node].children.clone() {
                        let (c_min, c_max) = self.depth_range(child);
                        total_min = min(total_min, c_min);
                        total_max = max(total_max, c_max);
                    }

                    (total_min + 1, total_max + 1)
                }
            }
        } else {
            (0, 0)
        }
    }

    /// selects the node to expand based on the PUCT formula/policy score if the visit count is 0
    pub fn select(&mut self) -> (usize, BoardStack, (usize, usize)) {
        let mut curr: usize = 0;
        let mut visited_nodes = Vec::new();
        debug_print!("{}", &"    selection:".to_string());
        let mut input_b: BoardStack = self.board.clone();
        debug_print!("{}", &format!("        board FEN: {}", &input_b.board()));
        let mut depth = 1;
        let mut max_depth: usize = 1;

        loop {
            let curr_node = &self.nodes[curr];
            if curr_node.children.is_empty() || input_b.is_terminal() {
                break;
            }
            // get number of visits for children
            // step 1, use curr.children vec<usize> to index tree.nodes (get a slice)
            let children = &curr_node.children;
            // step 2, iterate over them and get the child with highest PUCT value
            let mut total_visits = 0;
            for child in children.clone() {
                total_visits += self.nodes[child].visits;
            }
            (_, max_depth) = self.depth_range(curr);
            // pending visits of this round count towards N, so U and Q see the leaves already
            // chosen. A node with children has as many virtual visits as its children together.
            let parent_visits = curr_node.visits + curr_node.virtual_visits;
            debug_assert_eq!(
                curr_node.virtual_visits,
                children
                    .clone()
                    .map(|c| self.nodes[c].virtual_visits)
                    .sum::<u32>()
            );
            curr = children
                .clone()
                .max_by(|a, b| {
                    let parent_moves_left =
                        curr_node.total_evaluation.moves_left / curr_node.visits as f32;
                    let parent_q = curr_node.mean_q(input_b.board().side_to_move(), self.settings);
                    let a_node = &self.nodes[*a];
                    let b_node = &self.nodes[*b];
                    let a_puct = a_node.puct_formula(
                        parent_visits,
                        parent_moves_left,
                        parent_q,
                        input_b.board().side_to_move(),
                        self.settings,
                    );
                    let b_puct = b_node.puct_formula(
                        parent_visits,
                        parent_moves_left,
                        parent_q,
                        input_b.board().side_to_move(),
                        self.settings,
                    );

                    if a_puct == b_puct || curr_node.visits == 0 {
                        // if PUCT values are equal or parent visits == 0, use largest policy as tiebreaker
                        let a_policy = a_node.policy;
                        let b_policy = b_node.policy;
                        a_policy.partial_cmp(&b_policy).unwrap()
                    } else {
                        a_puct.partial_cmp(&b_puct).unwrap()
                    }
                })
                .expect("Error");

            // real visits only: virtual visits are kept apart and never reach `visits`
            assert!(total_visits + 1 == curr_node.visits);
            if !visited_nodes.contains(&curr) {
                visited_nodes.push(curr);
                debug_print!(
                    "{}",
                    &format!("        selected: {}", self.display_node(curr))
                );
            }
            input_b.play(self.nodes[curr].mv.expect("Error"));
            depth += 1;
        }

        debug_print!("{}", &format!("    {}", self.display_node(curr)));
        debug_print!("{}", &"        children:".to_string());

        for _node_id in visited_nodes {
            debug_print!(
                "{}",
                &format!("        node: {}", self.display_node(_node_id))
            );
        }

        (curr, input_b, (depth, max_depth))
    }

    /// builds the evaluation request of `bs` for `executor.rs` and the channel its result comes
    /// back on; `receive_and_expand` finishes the evaluation
    fn eval_request(bs: &BoardStack) -> (Packet, Receiver<ReturnMessage>) {
        debug_print!("    eval_and_expand:");

        let (resender_send, resender_recv) = flume::bounded::<ReturnMessage>(1);
        let pack = Packet {
            job: board_input(bs),
            resender: resender_send,
            id: generator_thread_name(),
            more_coming: false,
        };

        (pack, resender_recv)
    }

    /// waits for the network output of `bs` and calls `decoder.rs` to process it and expand
    /// `selected_node_idx`
    async fn receive_and_expand(
        &mut self,
        selected_node_idx: usize,
        bs: &BoardStack,
        resender_recv: Receiver<ReturnMessage>,
        cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
    ) -> Vec<usize> {
        let output = resender_recv.recv_async().await.unwrap();
        let output = match output {
            ReturnMessage::ReturnMessage(Ok(output)) => output,
            ReturnMessage::ReturnMessage(Err(_)) => panic!("error in returning!"),
        };

        assert!(generator_thread_name() == output.id);
        let idx_li = process_board_output(
            (&output.packet.0[..], &output.packet.1[..]),
            &selected_node_idx,
            self,
            bs,
            cache,
        );
        debug_print!("        expanded {}", self.display_node(selected_node_idx));
        idx_li
    }

    /// backpropagates the evaluation results up the tree
    pub fn backpropagate(&mut self, node: usize) {
        debug_print!("{}", &"    backpropagation:".to_string());
        let mut curr: Option<usize> = Some(node);
        let mut backprop_nodes_vec: Vec<usize> = Vec::new(); // keep track of the nodes used for backpropagation, for debug
        let mut num_backprop_times = 0.0;
        let current_node_net_eval = self.nodes[node].net_evaluation;
        while let Some(current) = curr {
            self.nodes[current].visits += 1;
            self.nodes[current].total_evaluation += current_node_net_eval;
            debug_print!(
                "{:?} {:?}",
                self.nodes[current].total_evaluation,
                current_node_net_eval
            );
            self.nodes[current].total_evaluation.moves_left += num_backprop_times;
            backprop_nodes_vec.push(current);
            curr = self.nodes[current].parent;
            num_backprop_times += 1.0;
        }

        for _current in backprop_nodes_vec {
            debug_print!(
                "{}",
                &format!("        updated node to {}", self.display_node(_current))
            );
        }
    }

    /// Displays information on a node (debug)
    #[cfg(debug_assertions)]
    pub fn display_node(&self, id: usize) -> String {
        let u: f32;
        let puct: f32;

        // get moves
        let mut curr: Option<usize> = Some(id);
        let mut bs_clone = self.board.clone();
        let mut mv_vec: Vec<Move> = Vec::new();

        while let Some(current) = curr {
            if let Some(mv) = self.nodes[current].mv {
                mv_vec.push(mv)
            }
            curr = self.nodes[current].parent;
        }

        mv_vec.reverse();

        for mv in mv_vec {
            bs_clone.play(mv);
        }

        match &self.nodes[id].parent {
            Some(parent) => {
                if self.nodes[*parent].visits == 0 {
                    u = f32::NAN;
                    puct = f32::NAN;
                } else {
                    let parent_visits =
                        self.nodes[*parent].visits + self.nodes[*parent].virtual_visits;
                    u = self.nodes[id].get_u_val(parent_visits, self.settings);

                    puct = self.nodes[id].puct_formula(
                        parent_visits,
                        self.nodes[*parent].total_evaluation.moves_left
                            / self.nodes[*parent].visits as f32,
                        self.nodes[*parent]
                            .mean_q(!bs_clone.board().side_to_move(), self.settings),
                        !bs_clone.board().side_to_move(),
                        self.settings,
                    );
                }
            }
            None => {
                u = f32::NAN;
                puct = f32::NAN;
            }
        }

        let parent_q = self.nodes[id].parent.map_or(f32::NAN, |parent| {
            self.nodes[parent].mean_q(!bs_clone.board().side_to_move(), self.settings)
        });

        let mv_n: String;

        match &self.nodes[id].mv {
            Some(mv) => {
                mv_n = format!("{}", mv);
            }
            None => {
                mv_n = "Null".to_string();
            }
        }

        let relative_evaluation = self.nodes[id]
            .total_evaluation
            .to_relative(!bs_clone.board().side_to_move());

        format!(
            "Node(action= {}, V= {}, N={}, W={}, P={}, Q={}, U={}, PUCT={}, len_children={}, wdl={}, w={}, d={}, l={}, M={}, M_total={})",
            mv_n,
            self.nodes[id].net_evaluation.value,
            self.nodes[id].visits,
            self.nodes[id].total_evaluation.value,
            self.nodes[id].policy,
            self.nodes[id].get_q_val(self.settings, relative_evaluation, parent_q),
            u,
            puct,
            self.nodes[id].children.len(),
            self.nodes[id].net_evaluation.wdl.w
                - self.nodes[id].net_evaluation.wdl.l,
            self.nodes[id].net_evaluation.wdl.w,
            self.nodes[id].net_evaluation.wdl.d,
            self.nodes[id].net_evaluation.wdl.l,
            self.nodes[id].net_evaluation.moves_left,
            self.nodes[id].total_evaluation.moves_left
                / self.nodes[id].visits as f32,
        )
    }

    /// Release-mode stub.
    ///
    /// Calls to this function normally disappear because they occur
    /// inside debug_print!, but this keeps the API type-correct if
    /// the function is referenced elsewhere.
    #[cfg(not(debug_assertions))]
    #[inline(always)]
    pub fn display_node(&self, _id: usize) -> String {
        String::new()
    }
}

impl fmt::Display for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg: String;
        match &self.nodes[0].mv {
            Some(mv) => {
                let m1 = "This is object of type Node and represents action ";
                let m2 = format!("{}", mv);
                msg = m1.to_string() + &m2;
            }
            None => {
                msg = "Node at starting board position".to_string();
            }
        }
        write!(f, "{}", msg)
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub parent: Option<usize>,
    pub children: Range<usize>,
    pub policy: f32,
    pub visits: u32,
    /// descents through this node still waiting for their leaf's evaluation in the current
    /// `Tree::step`. Zero between steps.
    pub virtual_visits: u32,
    pub net_evaluation: ZeroValuesAbs,
    pub total_evaluation: ZeroValuesAbs,
    pub mv: Option<Move>,
    pub move_idx: Option<Vec<usize>>,
}

impl Node {
    pub fn new(policy: f32, parent: Option<usize>, mv: Option<Move>) -> Node {
        Node {
            parent,
            children: 0..0,
            policy,
            visits: 0,
            virtual_visits: 0,
            net_evaluation: ZeroValuesAbs::nan(),
            total_evaluation: ZeroValuesAbs::zeros(),
            mv,
            move_idx: None,
        }
    }

    /// root settings (FPU, c_puct) apply when choosing among the root's children.
    /// PUCT is evaluated on the child being scored, so "root" means "parent is the root"
    /// (index 0 in `Tree.nodes`). The root itself (parent `None`) is never scored by PUCT.
    fn is_root_or_root_child(&self) -> bool {
        matches!(self.parent, None | Some(0))
    }

    /// mean value of this node for the player choosing it (`relative_evaluation` must be from
    /// that player's point of view). Each virtual visit counts as a loss (-1) for that player,
    /// so a pending leaf looks worse to the side that would pick it again. Without any visit it
    /// is the first-play urgency, which may be relative to `parent_q` (see `FpuMode`).
    pub fn get_q_val(
        &self,
        settings: SearchSettings,
        relative_evaluation: ZeroValuesPov,
        parent_q: f32,
    ) -> f32 {
        let fpu = settings.fpu;
        let n = self.visits + self.virtual_visits;
        if n > 0 {
            let total = match settings.wdl {
                EvalMode::Wdl => relative_evaluation.wdl.w - relative_evaluation.wdl.l,
                EvalMode::Value => relative_evaluation.value,
            };
            (total - self.virtual_visits as f32) / (n as f32)
        } else {
            if self.is_root_or_root_child() {
                fpu.root_fpu.value(parent_q)
            } else {
                fpu.children_fpu.value(parent_q)
            }
        }
    }

    /// mean value over this node's real visits from `player`'s point of view (NaN if unvisited)
    pub fn mean_q(&self, player: Color, settings: SearchSettings) -> f32 {
        let total = self.total_evaluation.to_relative(player);
        let total = match settings.wdl {
            EvalMode::Wdl => total.wdl.w - total.wdl.l,
            EvalMode::Value => total.value,
        };
        total / self.visits as f32
    }

    pub fn get_u_val(&self, parent_visits: u32, settings: SearchSettings) -> f32 {
        let c_puct = if self.is_root_or_root_child() {
            settings.c_puct.root_c_puct
        } else {
            settings.c_puct.children_c_puct
        };

        c_puct * self.policy * ((parent_visits - 1) as f32).sqrt()
            / (1.0 + (self.visits + self.virtual_visits) as f32)
    }

    /// `parent_visits` counts the parent's real and virtual visits; `player` is the side to
    /// move at the parent, i.e. the side choosing this node; `parent_q` is the parent's
    /// `mean_q` for that player
    pub fn puct_formula(
        &self,
        parent_visits: u32,
        parent_moves_left: f32,
        parent_q: f32,
        player: Color,
        settings: SearchSettings,
    ) -> f32 {
        assert!(self.visits + self.virtual_visits < parent_visits);

        let relative_evaluation = self.total_evaluation.to_relative(player);
        let u = self.get_u_val(parent_visits, settings);
        let q = self.get_q_val(settings, relative_evaluation, parent_q);
        if let Some(weights) = settings.moves_left {
            let m = if self.visits == 0 {
                0.0
            } else {
                (relative_evaluation.moves_left / self.visits as f32) - (parent_moves_left - 1.0)
            };

            let m_unit = if weights.moves_left_weight == 0.0 {
                0.0
            } else {
                let m_clipped = m.clamp(-weights.moves_left_clip, weights.moves_left_clip);
                (weights.moves_left_sharpness * m_clipped * -q).clamp(-1.0, 1.0)
            };

            q + u + weights.moves_left_weight * m_unit
        } else {
            q + u
        }
    }

    /// recursively prints the tree containing information about each node (debug)
    #[cfg(debug_assertions)]
    pub fn layer_p(&self, depth: u8, max_tree_print_depth: u8, tree: &Tree) {
        let indent = "    ".repeat(depth as usize + 2);

        if depth <= max_tree_print_depth && !self.children.is_empty() {
            for c in self.children.clone() {
                debug_print!("{}", &format!("{}{}", indent, tree.display_node(c)));
                tree.nodes[c].layer_p(depth + 1, max_tree_print_depth, tree);
            }
        }
    }

    /// recursively prints the tree containing information about each node.
    ///
    /// No release implementation is required because this is purely
    /// a debug utility.
    #[cfg(debug_assertions)]
    pub fn display_full_tree(&self, tree: &Tree) {
        debug_print!("{}", &"        root node:".to_string());
        debug_print!("{}", &format!("            {}", tree.display_node(0)));
        debug_print!("{}", &"        children:".to_string());

        let max_tree_print_depth: u8 = 3;

        debug_print!("{}", &format!("    {}", tree.display_node(0)));

        self.layer_p(0, max_tree_print_depth, tree);
    }
}

#[derive(PartialEq, Clone, Debug, Copy, Default)]
pub struct Wdl {
    pub w: f32,
    pub d: f32,
    pub l: f32,
}

impl Wdl {
    /// utility function that inverts the winning and losing probabilities
    pub fn flip(self) -> Self {
        Wdl {
            w: self.l,
            d: self.d,
            l: self.w,
        }
    }
    /// utility function that returns a `Wdl` struct with all values initialised as `f32::NAN`
    pub fn nan() -> Self {
        Wdl {
            w: f32::NAN,
            d: f32::NAN,
            l: f32::NAN,
        }
    }
    /// utility function that returns a `Wdl` struct with a win/loss value of 0.
    pub fn zeros() -> Self {
        Wdl {
            w: 0.0,
            d: 0.0,
            l: 0.0,
        }
    }
    pub fn get_average(self, visits: u32) -> Self {
        Self {
            w: self.w / visits as f32,
            d: self.d / visits as f32,
            l: self.l / visits as f32,
        }
    }
}

impl std::ops::AddAssign for Wdl {
    fn add_assign(&mut self, rhs: Self) {
        self.w += rhs.w;
        self.d += rhs.d;
        self.l += rhs.l;
    }
}

/// computes the best move using MCTS with nn given the number of total MCTS iteration. (handles tree creation as well).
/// to reuse cache simply pass a mutable reference `&mut LruCache<CacheEntryKey, ZeroEvaluationAbs>` while repeatedly calling the function
pub async fn get_move(
    bs: BoardStack,
    tensor_exe_send: &Sender<Packet>,
    settings: SearchSettings,
    id: usize,
    cache: &mut LruCache<CacheEntryKey, ZeroEvaluationAbs>,
    stop_signal: Option<Receiver<crate::uci::UCIMsg>>,
) -> (
    Move,
    ZeroEvaluationAbs,
    Option<Vec<usize>>,
    ZeroEvaluationAbs,
    u32,
) {
    let sw_uci = Instant::now();
    let thread_name = format!("generator-{}", id);
    let mut tree = Tree::new(bs, settings);
    if tree.board.is_terminal() {
        panic!("No valid move!/Board is already game over!");
    }
    match settings.max_nodes {
        Some(max_nodes) => {
            let min_visits_for_policy = 2;
            let target_visits = (max_nodes as u32).max(min_visits_for_policy);
            while tree.nodes[0].visits < target_visits {
                if let Some(ref signal) = stop_signal {
                    match signal.try_recv() {
                        Ok(_) if tree.nodes[0].visits >= min_visits_for_policy => break,
                        Err(TryRecvError::Disconnected)
                            if tree.nodes[0].visits >= min_visits_for_policy =>
                        {
                            break;
                        }
                        _ => {}
                    }
                }
                debug_print!("{}", &format!("step {}", tree.nodes[0].visits));
                debug_print!(
                    "{}",
                    &format!("thread {}, step {}", thread_name, tree.nodes[0].visits)
                );

                let get_move_debugger = TimeStampDebugger::create_debug();

                tree.step(tensor_exe_send, sw_uci, id, cache).await;

                if id % 512 == 0 {
                    get_move_debugger.record("mcts_step", &thread_name);
                }
            }
        }
        None => {
            panic!("`max_nodes` is None! Must have a non-zero Some(u128) for data generation!")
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
        debug_print!("{}", &tree.display_node(child));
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
        debug_print!("{}", tree.display_node(_child));
    }

    // tree.nodes[0].display_full_tree(&tree);

    let net_evaluation = ZeroEvaluationAbs {
        // network evaluation, NOT search/empirical data
        values: tree.nodes[0].net_evaluation,
        policy: tree.root_net_policy.expect("root network policy missing"),
    };

    let search_data = ZeroEvaluationAbs {
        // empirical search data
        values: tree.nodes[0].total_evaluation,
        policy: pi,
    }
    .get_average(tree.nodes[0].visits);

    (
        best_move.expect("Error"),
        net_evaluation,
        tree.nodes[0].clone().move_idx,
        search_data,
        tree.nodes[0].visits,
    )
}
