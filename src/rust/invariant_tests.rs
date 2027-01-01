//! Invariant tests for search, inference input and replay-file output.
//!
//! Every test here drives the real code (`Tree::step`, `DataGen::play_game`, `BinaryOutput`)
//! against a stub network instead of a TorchScript model. The stub is a pure function of the
//! input tensor the search sends it, so each expected value can be recomputed independently
//! from the position. The policy is uniform unless a test needs to tell moves apart.
//!
//! `.ai/INVARIANTS.md` (local, untracked) lists each invariant with the test that checks it.
//! The ids in the comments below (S1, P1, ...) refer to that file.

use crate::{
    boardmanager::BoardStack,
    cache::CacheEntryKey,
    dataformat::{Simulation, ZeroEvaluationAbs, ZeroValuesAbs, ZeroValuesPov},
    decoder::{board_data, convert_board, extract_policy, policy_index},
    executor::{Packet, ReturnMessage, ReturnPacket},
    fileformat::{
        tests::{read_records, Record},
        BinaryOutput,
    },
    mcts_trainer::{EvalMode, Tree, TypeRequest, Wdl},
    mvs::get_contents,
    selfplay::{
        self_play_settings, CollectorMessage, DataGen, MAX_GAME_PLIES, NUM_EXECUTORS,
        TEMPERATURE_CUTOFF_PLIES,
    },
    settings::{CPUCTSettings, FPUSettings, FpuMode, PSTSettings, SearchSettings},
    unfinished::{UnfinishedGames, MOVE_OFFSET},
};
use cozy_chess::{Board, Color, Move};
use lru::LruCache;
use std::num::NonZeroUsize;

// ---- the stub network ----------------------------------------------------------------------

const INPUT_SCALARS: usize = 8;
const PLANE: usize = 64;
/// Material weights for the 6 piece planes of one colour (pawn to king).
const PIECE_VALUES: [f32; 6] = [1.0, 3.0, 3.0, 5.0, 9.0, 0.0];

#[derive(Clone, Copy, Debug)]
enum StubValue {
    /// The same side-to-move evaluation for every position. `value == w - l`, so any
    /// average of these and of terminal values also satisfies `value == w - l`.
    Constant,
    /// Side-to-move material balance read from the input planes (us minus them).
    Material,
}

#[derive(Clone, Copy, Debug)]
enum StubPolicy {
    /// All logits zero: a uniform prior over legal moves.
    Uniform,
    /// A distinct logit per policy index, so a prior attached to the wrong move shows up.
    Marked,
}

/// WDL logits of the constant stub; softmax gives w - l = 0.5752.
const CONSTANT_WDL_LOGITS: [f32; 3] = [1.0, 0.0, -1.0];
/// atanh(0.5752), so that tanh(value logit) == w - l for the constant stub.
const CONSTANT_VALUE_LOGIT: f32 = 0.655_3;
const STUB_MOVES_LEFT: f32 = 7.0;

fn marked_logit(index: usize) -> f32 {
    ((index * 7919) % 211) as f32 / 50.0
}

/// Raw network outputs `([v_logit, w, d, l, moves_left], policy_logits)` for one input.
fn stub_outputs(input: &[f32], value: StubValue, policy: StubPolicy) -> ([f32; 5], Vec<f32>) {
    let head = match value {
        StubValue::Constant => [
            CONSTANT_VALUE_LOGIT,
            CONSTANT_WDL_LOGITS[0],
            CONSTANT_WDL_LOGITS[1],
            CONSTANT_WDL_LOGITS[2],
            STUB_MOVES_LEFT,
        ],
        StubValue::Material => {
            let plane_sum = |plane: usize| -> f32 {
                let start = (INPUT_SCALARS + plane) * PLANE;
                input[start..start + PLANE].iter().sum()
            };
            let us: f32 = (0..6).map(|p| PIECE_VALUES[p] * plane_sum(p)).sum();
            let them: f32 = (0..6).map(|p| PIECE_VALUES[p] * plane_sum(6 + p)).sum();
            let x = 0.2 * (us - them);
            [x, x, 0.0, -x, STUB_MOVES_LEFT]
        }
    };
    let n = get_contents().len();
    let logits = match policy {
        StubPolicy::Uniform => vec![0.0; n],
        StubPolicy::Marked => (0..n).map(marked_logit).collect(),
    };
    (head, logits)
}

/// Stands in for `executor.rs`: answers each request with `stub_outputs` of its input.
fn spawn_stub(value: StubValue, policy: StubPolicy) -> flume::Sender<Packet> {
    let (send, recv) = flume::unbounded::<Packet>();
    std::thread::spawn(move || {
        for packet in recv.iter() {
            let (head, logits) = stub_outputs(&packet.job, value, policy);
            let _ = packet
                .resender
                .send(ReturnMessage::ReturnMessage(Ok(ReturnPacket {
                    packet: (head.to_vec(), logits),
                    id: packet.id,
                })));
        }
    });
    send
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// What `process_board_output` should store for `bs`, from the side to move's point of view,
/// recomputed here without the search: the decoding rules are tanh for the value, softmax for
/// WDL and the legal-move policy, and moves left clamped at 0.
fn expected_pov(bs: &BoardStack, value: StubValue) -> ZeroValuesPov {
    let input = Vec::<f32>::try_from(convert_board(bs)).unwrap();
    let (head, _) = stub_outputs(&input, value, StubPolicy::Uniform);
    let wdl = softmax(&head[1..4]);
    ZeroValuesPov {
        value: head[0].tanh(),
        wdl: Wdl {
            w: wdl[0],
            d: wdl[1],
            l: wdl[2],
        },
        moves_left: head[4].max(0.0),
    }
}

fn expected_priors(bs: &BoardStack, policy: StubPolicy) -> Vec<(Move, f32)> {
    let input = Vec::<f32>::try_from(convert_board(bs)).unwrap();
    let (_, logits) = stub_outputs(&input, StubValue::Constant, policy);
    let (moves, indices) = extract_policy(bs, get_contents());
    let legal_logits: Vec<f32> = indices.iter().map(|&i| logits[i]).collect();
    moves.into_iter().zip(softmax(&legal_logits)).collect()
}

// ---- search helpers ------------------------------------------------------------------------

fn settings(search_type: TypeRequest, nodes: u128) -> SearchSettings {
    SearchSettings {
        fpu: FPUSettings {
            root_fpu: FpuMode::Fixed(0.1),
            children_fpu: FpuMode::Fixed(0.1),
        },
        wdl: EvalMode::Wdl,
        moves_left: None,
        c_puct: CPUCTSettings {
            root_c_puct: 2.0,
            children_c_puct: 2.0,
        },
        max_nodes: Some(nodes),
        alpha: 0.3,
        eps: 0.25,
        search_type,
        pst: PSTSettings {
            root_pst: 1.75,
            children_pst: 1.5,
        },
        batch_size: 1,
    }
}

fn new_cache() -> LruCache<CacheEntryKey, ZeroEvaluationAbs> {
    LruCache::new(NonZeroUsize::new(100_000).unwrap())
}

/// Deterministic search (no Dirichlet noise, no root PST) with the given stub, one leaf per
/// step whatever `VIRTUAL_LEAVES` says.
fn search(fen: &str, nodes: u32, value: StubValue, policy: StubPolicy) -> Tree {
    search_k(fen, nodes, value, policy, 1)
}

/// `search` gathering up to `k` leaves per step (virtual-loss leaf batching).
fn search_k(fen: &str, nodes: u32, value: StubValue, policy: StubPolicy, k: usize) -> Tree {
    let bs = BoardStack::new(Board::from_fen(fen, false).unwrap());
    let mut tree = Tree::new(bs, settings(TypeRequest::NonTrainerSearch, nodes as u128));
    tree.virtual_leaves = k;
    let sender = spawn_stub(value, policy);
    let mut cache = new_cache();
    let sw = std::time::Instant::now();
    futures::executor::block_on(async {
        while tree.nodes[0].visits < nodes {
            tree.step(&sender, sw, 1, &mut cache).await;
        }
    });
    tree
}

/// The position at `node`, rebuilt by replaying the moves on the path from the root.
fn board_at(tree: &Tree, node: usize) -> BoardStack {
    let mut path = vec![];
    let mut cur = node;
    while let Some(parent) = tree.nodes[cur].parent {
        path.push(tree.nodes[cur].mv.unwrap());
        cur = parent;
    }
    let mut bs = tree.board.clone();
    for mv in path.into_iter().rev() {
        bs.play(mv);
    }
    bs
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn assert_values_close(actual: ZeroValuesPov, expected: ZeroValuesPov, what: &str) {
    let pairs = [
        ("value", actual.value, expected.value),
        ("w", actual.wdl.w, expected.wdl.w),
        ("d", actual.wdl.d, expected.wdl.d),
        ("l", actual.wdl.l, expected.wdl.l),
        ("moves_left", actual.moves_left, expected.moves_left),
    ];
    for (name, a, e) in pairs {
        assert!(close(a, e, 1e-5), "{what}: {name} is {a}, expected {e}");
    }
}

/// Positions where both colours have captures, checks and quiet moves, in both colours.
const SEARCH_FENS: [&str; 4] = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",
    "rnbqkb1r/pppp1ppp/5n2/4p3/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 1 3",
    "r3k2r/pPpp1ppp/8/3Pp3/8/8/PPP2PPP/R3K2R w KQkq e6 0 1",
    "r3k2r/ppp2ppp/8/8/3pP3/8/PpPP1PPP/R3K2R b KQkq e3 0 1",
];

// ---- S: perspective and sign ---------------------------------------------------------------

/// S1 (with 1 and 8 leaves per step). The network's output is from the side to move's point of view, and the tree stores
/// it in absolute (White) terms: `net_evaluation.to_relative(stm)` of every expanded node
/// equals the stub's output for that node's own position.
#[test]
fn s1_tree_stores_the_side_to_move_net_output_as_absolute() {
    for (fen, k) in SEARCH_FENS.iter().flat_map(|f| [(*f, 1), (*f, 8)]) {
        let tree = search_k(fen, 300, StubValue::Material, StubPolicy::Uniform, k);
        let mut checked = 0;
        for node in 0..tree.nodes.len() {
            if tree.nodes[node].visits == 0 {
                continue;
            }
            let bs = board_at(&tree, node);
            if bs.is_terminal() {
                continue;
            }
            let stm = bs.board().side_to_move();
            let stored = tree.nodes[node].net_evaluation.to_relative(stm);
            assert_values_close(stored, expected_pov(&bs, StubValue::Material), fen);
            checked += 1;
        }
        assert!(checked > 50, "{fen}: only {checked} expanded nodes");
    }
}

/// S2. A terminal node is scored from the result alone, in absolute terms: White win is
/// (+1, [1, 0, 0]), Black win is (-1, [0, 0, 1]), a draw is (0, [0, 1, 0]); moves left 0.
#[test]
fn s2_terminal_nodes_are_scored_by_the_winner() {
    for fen in SEARCH_FENS {
        let tree = search(fen, 300, StubValue::Material, StubPolicy::Uniform);
        for node in 0..tree.nodes.len() {
            let bs = board_at(&tree, node);
            if tree.nodes[node].visits == 0 || !bs.is_terminal() {
                continue;
            }
            let expected = match bs.winner() {
                Some(Color::White) => (1.0, [1.0, 0.0, 0.0]),
                Some(Color::Black) => (-1.0, [0.0, 0.0, 1.0]),
                None => (0.0, [0.0, 1.0, 0.0]),
            };
            let e = tree.nodes[node].net_evaluation;
            assert_eq!((e.value, [e.wdl.w, e.wdl.d, e.wdl.l]), expected, "{fen}");
            assert_eq!(e.moves_left, 0.0);
        }
    }
}

/// S3 (with 1 and 8 leaves per step). With a material-only evaluator and a uniform prior, the search must win a hanging
/// queen, for White and for Black, and report a positive root Q for the side to move.
/// A sign error anywhere between net output, backup and PUCT turns this into avoiding it.
#[test]
fn s3_search_wins_a_hanging_queen_for_either_colour() {
    for (fen, capture, k) in [
        ("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", "d2d5"),
        ("4k3/3r4/8/8/3Q4/8/8/4K3 b - - 0 1", "d7d4"),
    ]
    .iter()
    .flat_map(|&(f, c)| [(f, c, 1), (f, c, 8)])
    {
        let tree = search_k(fen, 400, StubValue::Material, StubPolicy::Uniform, k);
        let capture: Move = capture.parse().unwrap();
        let best = tree.nodes[0]
            .children
            .clone()
            .max_by_key(|&c| tree.nodes[c].visits)
            .unwrap();
        assert_eq!(tree.nodes[best].mv, Some(capture), "{fen}");

        let stm = tree.board.board().side_to_move();
        let root = tree.nodes[0].total_evaluation.to_relative(stm);
        let q = (root.wdl.w - root.wdl.l) / tree.nodes[0].visits as f32;
        assert!(q > 0.0, "{fen}: root Q for the side to move is {q}");
    }
}

// ---- B: backup -----------------------------------------------------------------------------

/// B1 (with 1 and 8 leaves per step). Backup adds absolute values with no sign change. For every node:
///   visits = own + sum(child visits), with own >= 1 once visited
///   total  = own * net_evaluation + sum(child totals)            (value and WDL)
///   total.moves_left = own * net.moves_left + sum(child total.moves_left + child visits)
#[test]
fn b1_backup_conserves_visits_and_values() {
    for (fen, k) in SEARCH_FENS.iter().flat_map(|f| [(*f, 1), (*f, 8)]) {
        let tree = search_k(fen, 300, StubValue::Material, StubPolicy::Uniform, k);
        for (i, node) in tree.nodes.iter().enumerate() {
            if node.visits == 0 {
                continue;
            }
            let child_visits: u32 = node.children.clone().map(|c| tree.nodes[c].visits).sum();
            assert!(node.visits > child_visits, "{fen}: node {i}");
            let own = (node.visits - child_visits) as f32;

            let mut expected = ZeroValuesAbs::zeros();
            expected.value = own * node.net_evaluation.value;
            expected.wdl = Wdl {
                w: own * node.net_evaluation.wdl.w,
                d: own * node.net_evaluation.wdl.d,
                l: own * node.net_evaluation.wdl.l,
            };
            expected.moves_left = own * node.net_evaluation.moves_left;
            for c in node.children.clone() {
                let child = &tree.nodes[c];
                if child.visits == 0 {
                    continue;
                }
                expected.value += child.total_evaluation.value;
                expected.wdl.w += child.total_evaluation.wdl.w;
                expected.wdl.d += child.total_evaluation.wdl.d;
                expected.wdl.l += child.total_evaluation.wdl.l;
                expected.moves_left += child.total_evaluation.moves_left + child.visits as f32;
            }
            let t = node.total_evaluation;
            for (name, a, e) in [
                ("value", t.value, expected.value),
                ("w", t.wdl.w, expected.wdl.w),
                ("d", t.wdl.d, expected.wdl.d),
                ("l", t.wdl.l, expected.wdl.l),
                ("moves_left", t.moves_left, expected.moves_left),
            ] {
                assert!(close(a, e, 1e-4), "{fen}: node {i} total {name} {a} != {e}");
            }
        }
    }
}

// ---- P: policy alignment -------------------------------------------------------------------

/// P1. Child i of a node holds the prior of its own move: the softmax over legal moves of
/// `logits[policy_index(move)]`. The root has no PST in a non-trainer search; other nodes
/// get `p^children_pst`, renormalised. `move_idx` lists the policy indices in child order.
#[test]
fn p1_child_priors_follow_their_own_policy_index() {
    for fen in SEARCH_FENS {
        let tree = search(fen, 40, StubValue::Constant, StubPolicy::Marked);
        let pst = tree.settings.pst.children_pst;
        let mut checked = 0;
        for node in 0..tree.nodes.len() {
            let n = &tree.nodes[node];
            if n.children.is_empty() {
                continue;
            }
            let bs = board_at(&tree, node);
            let mut expected = expected_priors(&bs, StubPolicy::Marked);
            if node != 0 {
                let sum: f32 = expected.iter().map(|(_, p)| p.powf(pst)).sum();
                for (_, p) in expected.iter_mut() {
                    *p = p.powf(pst) / sum;
                }
            }
            let children: Vec<usize> = n.children.clone().collect();
            assert_eq!(children.len(), expected.len(), "{fen}");
            for (&c, (mv, p)) in children.iter().zip(&expected) {
                assert_eq!(tree.nodes[c].mv, Some(*mv), "{fen}: child order");
                assert!(
                    close(tree.nodes[c].policy, *p, 1e-5),
                    "{fen}: prior of {mv} is {}, expected {p}",
                    tree.nodes[c].policy
                );
            }
            let indices: Vec<usize> = children
                .iter()
                .map(|&c| policy_index(&bs, tree.nodes[c].mv.unwrap(), get_contents()))
                .collect();
            assert_eq!(n.move_idx.as_ref(), Some(&indices), "{fen}: move_idx");
            checked += 1;
        }
        assert!(checked > 5, "{fen}: only {checked} expanded nodes");
    }
}

// ---- R: self-play records ------------------------------------------------------------------

// Scalar positions in a record, in `Scalars::NAMES` order.
const POS_INDEX: usize = 1;
const GAME_LENGTH: usize = 2;
const ZERO_VISITS: usize = 3;
const IS_FINAL: usize = 5;
const IS_TERMINAL: usize = 6;
const HIT_MOVE_LIMIT: usize = 7;
const AVAILABLE: usize = 8;
const PLAYED_MV: usize = 9;
const FINAL: usize = 11;
const ZERO: usize = 16;
const NET: usize = 21;

fn values_at(r: &Record, at: usize) -> ZeroValuesPov {
    let s = &r.scalars;
    ZeroValuesPov {
        value: s[at],
        wdl: Wdl {
            w: s[at + 1],
            d: s[at + 2],
            l: s[at + 3],
        },
        moves_left: s[at + 4],
    }
}

fn packed_bools(bs: &BoardStack) -> Vec<u8> {
    let (_, bools) = board_data(bs);
    bools
        .chunks(8)
        .map(|c| c.iter().enumerate().fold(0u8, |b, (j, &x)| b | ((x as u8) << j)))
        .collect()
}

/// The 21x8x8 network input rebuilt from a stored record.
fn input_from_record(r: &Record) -> Vec<f32> {
    let mut x = Vec::with_capacity(21 * 64);
    for &s in &r.input_scalars {
        x.extend(std::iter::repeat(s).take(64));
    }
    for i in 0..13 * 64 {
        x.push(((r.bools[i / 8] >> (i % 8)) & 1) as f32);
    }
    x
}

fn play_selfplay_game(start: &str, nodes: u128, sender: &flume::Sender<Packet>) -> Simulation {
    let (nps_send, _nps_recv) = flume::unbounded::<CollectorMessage>();
    let mut cache = new_cache();
    let bs = BoardStack::new(Board::from_fen(start, false).unwrap());
    let settings = settings(TypeRequest::TrainerSearch(None), nodes);
    futures::executor::block_on(DataGen { iterations: 1 }.play_game(
        sender,
        &nps_send,
        &settings,
        0,
        &mut cache,
        Some(bs),
        None,
    ))
}

/// R1-R7. Self-play with the constant stub, written by `BinaryOutput` and read back raw.
/// For every game and every position:
///   R1 the stored input is exactly `convert_board` of the position (the network input);
///   R2 consecutive records are linked by the played move, and `played_mv` is its index;
///   R3 the policy target is (policy_index(move), visits / sum of child visits) per legal move;
///   R4 v is the stub's side-to-move output, so v > 0 and w > l for both colours;
///   R5 z is the result from the side to move's point of view (+1 winner, -1 loser, 0 draw);
///   R6 q, v and z satisfy value == w - l (values and WDL flip together);
///   R7 moves left is game_length + 1 - pos_index, and 0 at the appended final position.
#[test]
fn r_selfplay_records_match_search_inputs_and_results() {
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    let starts = [
        ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 64),
        ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", 64),
        ("8/8/4k3/8/3PK3/8/8/8 w - - 0 1", 8),
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 8),
    ];
    // Moves are sampled from visit counts, so a mate in one is usually but not always played.
    // Replay each mate-in-one start until the side with the mate wins, so z for a White win
    // and a Black win is always exercised (each try succeeds well over half the time).
    let sims: Vec<Simulation> = starts
        .iter()
        .enumerate()
        .map(|(i, &(fen, nodes))| {
            let mut sim = play_selfplay_game(fen, nodes, &sender);
            for _ in 0..30 {
                let mating_side = [Some(Color::White), Some(Color::Black)].get(i);
                if mating_side.map_or(true, |&w| sim.final_board.winner() == w) {
                    break;
                }
                sim = play_selfplay_game(fen, nodes, &sender);
            }
            sim
        })
        .collect();

    let path = std::env::temp_dir().join(format!("tzrust-invariants-{}", std::process::id()));
    let mut out = BinaryOutput::new(&path, "chess").unwrap();
    for sim in &sims {
        out.append(sim).unwrap();
    }
    out.finish().unwrap();
    let (records, _, json) = read_records(&path);
    for ext in ["bin", "off", "json"] {
        let _ = std::fs::remove_file(path.with_extension(ext));
    }
    assert_eq!(json["game_count"].as_u64(), Some(sims.len() as u64));

    let net = expected_pov(&BoardStack::new(Board::default()), StubValue::Constant);
    assert!(net.value > 0.0 && net.wdl.w > net.wdl.l);
    let mut colours_seen = [false; 2];
    let mut r = records.iter();

    for sim in &sims {
        let n = sim.positions.len();
        let winner = sim.final_board.winner();
        let boards: Vec<&BoardStack> = sim
            .positions
            .iter()
            .map(|p| &p.board)
            .chain(std::iter::once(&sim.final_board))
            .collect();

        for (pi, bs) in boards.iter().enumerate() {
            let rec = r.next().expect("fewer records than positions");
            let stm = bs.board().side_to_move();
            let is_final = pi == n;
            let ctx = format!("game from {}, position {pi}", sim.start_board().board());

            // R1
            assert_eq!(rec.bools, packed_bools(bs), "{ctx}: input bools");
            assert_eq!(
                input_from_record(rec),
                Vec::<f32>::try_from(convert_board(bs)).unwrap(),
                "{ctx}: stored input differs from the network input"
            );

            assert_eq!(rec.scalars[POS_INDEX], pi as f32, "{ctx}");
            assert_eq!(rec.scalars[GAME_LENGTH], n as f32, "{ctx}");
            assert_eq!(rec.scalars[IS_FINAL], is_final as u8 as f32, "{ctx}");

            // R5, R6, R7 for z
            let z = values_at(rec, FINAL);
            let expected_z = match winner {
                Some(w) if w == stm => 1.0,
                Some(_) => -1.0,
                None => 0.0,
            };
            assert_eq!(z.value, expected_z, "{ctx}: z from the side to move");
            assert_eq!(z.value, z.wdl.w - z.wdl.l, "{ctx}: z value vs WDL");
            let ml = if is_final { 0 } else { n + 1 - pi };
            assert_eq!(z.moves_left, ml as f32, "{ctx}: final moves left");

            if is_final {
                assert_eq!(
                    rec.scalars[IS_TERMINAL],
                    sim.final_board.is_terminal() as u8 as f32
                );
                assert_eq!(
                    rec.scalars[HIT_MOVE_LIMIT],
                    !sim.final_board.is_terminal() as u8 as f32
                );
                assert_eq!(rec.scalars[PLAYED_MV], -1.0);
                assert!(rec.policy.is_empty());
                continue;
            }
            colours_seen[(stm == Color::Black) as usize] = true;
            let pos = &sim.positions[pi];

            // R2
            let mut next = (*bs).clone();
            next.play(pos.played_mv);
            assert_eq!(
                packed_bools(&next),
                packed_bools(boards[pi + 1]),
                "{ctx}: next record is not this position after the played move"
            );
            assert_eq!(
                rec.scalars[PLAYED_MV],
                policy_index(bs, pos.played_mv, get_contents()) as f32,
                "{ctx}: played_mv index"
            );

            // R3
            let (_, indices) = extract_policy(bs, get_contents());
            let mut expected_policy: Vec<(u32, f32)> = indices
                .iter()
                .map(|&i| i as u32)
                .zip(pos.zero_evaluation.policy.iter().copied())
                .collect();
            expected_policy.sort_by_key(|&(i, _)| i);
            assert_eq!(rec.scalars[AVAILABLE], indices.len() as f32);
            assert_eq!(rec.policy, expected_policy, "{ctx}: policy target");
            let child_visits = rec.scalars[ZERO_VISITS] - 1.0;
            let sum: f32 = rec.policy.iter().map(|&(_, p)| p).sum();
            assert!((sum - 1.0).abs() < 1e-5, "{ctx}: policy sums to {sum}");
            for &(_, p) in &rec.policy {
                let visits = p * child_visits;
                assert!(
                    (visits - visits.round()).abs() < 1e-3,
                    "{ctx}: policy {p} is not visits / {child_visits}"
                );
            }

            // R4
            assert_values_close(values_at(rec, NET), net, &format!("{ctx}: v"));

            // R6 for q
            let q = values_at(rec, ZERO);
            assert!(
                close(q.value, q.wdl.w - q.wdl.l, 1e-4),
                "{ctx}: q value {} vs w - l {}",
                q.value,
                q.wdl.w - q.wdl.l
            );
            assert!(close(q.wdl.w + q.wdl.d + q.wdl.l, 1.0, 1e-4));
        }
    }
    assert!(r.next().is_none(), "more records than positions");
    assert_eq!(colours_seen, [true, true], "records must cover both colours");
    assert_eq!(sims[0].final_board.winner(), Some(Color::White), "decisive game for White");
    assert_eq!(sims[1].final_board.winner(), Some(Color::Black), "decisive game for Black");
}

// ---- M: match play (enginetest, trainenginetest) -------------------------------------------

/// M1. The winner of a finished game is the side that is not to move at a `Won` terminal,
/// however many plies were played and whichever colour started.
#[test]
fn m1_winner_is_the_side_not_to_move_at_checkmate() {
    for (fen, moves, winner) in [
        // White mates in one ply from a White-to-move start (odd ply count)
        ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", &["a1a8"][..], Some(Color::White)),
        // Black mates in one ply from a Black-to-move start (odd ply count)
        ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", &["a8a1"][..], Some(Color::Black)),
        // fool's mate from the start position: Black wins after an even ply count
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &["f2f3", "e7e5", "g2g4", "d8h4"][..],
            Some(Color::Black),
        ),
        // threefold repetition is a draw
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"][..],
            None,
        ),
    ] {
        let mut bs = BoardStack::new(Board::from_fen(fen, false).unwrap());
        for mv in moves {
            assert!(!bs.is_terminal());
            bs.play(mv.parse().unwrap());
        }
        assert!(bs.is_terminal(), "{fen}");
        assert_eq!(bs.winner(), winner, "{fen} {moves:?}");
    }
}

/// M2. In a match game engine 0 plays White iff `engine0_white`, decided by the side to move
/// (so an opening with Black to move does not swap the engines' colours).
#[test]
fn m2_engine_is_chosen_by_side_to_move() {
    use crate::boardmanager::engine_index;
    assert_eq!(engine_index(Color::White, true), 0);
    assert_eq!(engine_index(Color::Black, true), 1);
    assert_eq!(engine_index(Color::White, false), 1);
    assert_eq!(engine_index(Color::Black, false), 0);
}

// ---- U: UCI --------------------------------------------------------------------------------

/// U1. `go nodes N` is honoured; on a clock or with `movetime` only time limits the search, and
/// with no limit the default of 1600 visits is used.
#[test]
fn u1_go_nodes_sets_the_visit_limit() {
    use crate::uci::go_visit_limit;
    assert_eq!(go_visit_limit(Some(800), false), 800);
    assert_eq!(go_visit_limit(None, false), 1600);
    assert_eq!(go_visit_limit(Some(50), true), 50);
    // 30 s on the clock used to mean 100 visits, however fast the network was
    assert!(go_visit_limit(None, true) >= 100_000);
}

// ---- V: virtual-loss leaf batching ---------------------------------------------------------
//
// `Tree::step` gathers up to k = `Tree::virtual_leaves` (`VIRTUAL_LEAVES`) leaves per step.
// Invariants:
//   V1  k = 1 builds exactly the tree the sequential search built before batching existed.
//   V2  After every step no node has a virtual visit; the root gains exactly one real visit
//       per descent that was not a collision (terminal and cache-hit leaves included), which
//       is between 1 and k, and never passes the node limit. For every node with children,
//       visits = 1 + sum of the children's visits.
//   V3  Mid-step, the virtual visits of any node with children equal the sum of its
//       children's, the root holds one per pending leaf, and removing them restores the tree.
//   V4  A virtual visit is a loss for the side choosing the move, in that side's frame:
//       Q = (W_pov - vv) / (N + vv), at White- and Black-to-move parents alike. Real totals
//       (stored White-absolute) are untouched.
//   V5  The whole selection score equals kZero's formula while leaves are pending.
// S1, S3 and B1 also run with k = 8.

/// FNV-1a over every node's parent, move, visits, prior and value totals (bit-exact).
fn tree_fingerprint(tree: &Tree) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for node in &tree.nodes {
        eat(node.parent.map_or(u64::MAX, |p| p as u64));
        eat(node.mv.map_or(u64::MAX, |m| {
            let s = format!("{m}");
            s.bytes().fold(0u64, |a, b| a * 131 + b as u64)
        }));
        eat(node.visits as u64);
        eat(node.policy.to_bits() as u64);
        let t = node.total_evaluation;
        for v in [t.value, t.wdl.w, t.wdl.d, t.wdl.l, t.moves_left] {
            eat(v.to_bits() as u64);
        }
    }
    h
}

/// Hash of every node's parent, visits and move. Unlike `tree_fingerprint` it leaves out the
/// floats, whose last bit depends on how softmax is computed.
fn tree_shape(tree: &Tree) -> u64 {
    let mut h = 0u64;
    for node in &tree.nodes {
        let parent = node.parent.map_or(9_999_999, |p| p as u64);
        let mv = node.mv.map_or(0, |m| m.from as u64 * 64 + m.to as u64);
        for x in [parent, node.visits as u64, mv] {
            h = h.wrapping_mul(1_000_003) ^ x;
        }
    }
    h
}

/// V1. Recorded from a search whose bit-exact fingerprints matched the sequential search before
/// virtual loss was added, on the PR #38 tree plus the uv migration and UCI score commits
/// (06a57f2).
#[test]
fn v1_one_leaf_per_step_reproduces_the_sequential_search() {
    let expected: [(u64, usize); 4] = [
        (0x5983_9d3c_fd18_dfbc, 10020),
        (0xa2a2_5c19_1fb1_c359, 10393),
        (0xd5f5_23f4_579c_8a4d, 8886),
        (0x8945_d2be_9bd6_41f5, 8886),
    ];
    for (fen, (shape, len)) in SEARCH_FENS.iter().zip(expected) {
        let tree = search(fen, 300, StubValue::Material, StubPolicy::Marked);
        assert_eq!(tree.nodes.len(), len, "{fen}");
        assert_eq!(tree_shape(&tree), shape, "{fen}");
    }
}

/// V2. Step-by-step bookkeeping with several leaves per step. The node limit (300) is not a
/// multiple of most k, so the last step must be cut short to land on it exactly.
#[test]
fn v2_batched_steps_leave_no_virtual_visits_and_count_real_visits() {
    let nodes = 300;
    for fen in SEARCH_FENS
        .iter()
        .chain(["6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"].iter())
    {
        for k in [2, 8, 32] {
            let bs = BoardStack::new(Board::from_fen(fen, false).unwrap());
            let mut tree = Tree::new(bs, settings(TypeRequest::NonTrainerSearch, nodes as u128));
            tree.virtual_leaves = k;
            let sender = spawn_stub(StubValue::Material, StubPolicy::Uniform);
            let mut cache = new_cache();
            let sw = std::time::Instant::now();
            let mut collisions = 0;
            futures::executor::block_on(async {
                while tree.nodes[0].visits < nodes {
                    let before = tree.nodes[0].visits;
                    let stats = tree.step(&sender, sw, 1, &mut cache).await;
                    let gained = tree.nodes[0].visits - before;
                    assert!(stats.descents <= k, "{fen} k={k}: {stats:?}");
                    assert_eq!(
                        gained as usize,
                        stats.descents - stats.collisions,
                        "{fen} k={k}: {stats:?}"
                    );
                    assert!(gained >= 1, "{fen} k={k}: a step made no progress");
                    assert!(
                        tree.nodes[0].visits <= nodes,
                        "{fen} k={k}: passed the limit"
                    );
                    for (i, node) in tree.nodes.iter().enumerate() {
                        assert_eq!(node.virtual_visits, 0, "{fen} k={k}: node {i}");
                    }
                    collisions += stats.collisions;
                }
            });
            assert_eq!(tree.nodes[0].visits, nodes, "{fen} k={k}");
            for (i, node) in tree.nodes.iter().enumerate() {
                if node.children.is_empty() {
                    continue;
                }
                let child_visits: u32 = node.children.clone().map(|c| tree.nodes[c].visits).sum();
                assert_eq!(node.visits, 1 + child_visits, "{fen} k={k}: node {i}");
            }
            // the first step of every search expands only the root: the other k - 1
            // descents all reach the pending root
            assert!(collisions >= k - 1, "{fen} k={k}: {collisions} collisions");
        }
    }
}

/// V3. Virtual visits mid-step, using the same select / add / remove calls as `Tree::step`.
#[test]
fn v3_virtual_visits_are_consistent_mid_step() {
    for fen in SEARCH_FENS {
        let mut tree = search(fen, 200, StubValue::Material, StubPolicy::Uniform);
        let fingerprint = tree_fingerprint(&tree);
        let mut pending: Vec<usize> = vec![];
        for _ in 0..16 {
            let (leaf, bs, _) = tree.select();
            if bs.is_terminal() || tree.nodes[leaf].virtual_visits > 0 {
                continue;
            }
            tree.add_virtual_visit(leaf);
            pending.push(leaf);

            assert_eq!(
                tree.nodes[0].virtual_visits as usize,
                pending.len(),
                "{fen}"
            );
            for (i, node) in tree.nodes.iter().enumerate() {
                if node.children.is_empty() {
                    continue;
                }
                let sum: u32 = node
                    .children
                    .clone()
                    .map(|c| tree.nodes[c].virtual_visits)
                    .sum();
                assert_eq!(node.virtual_visits, sum, "{fen}: node {i}");
            }
            for (i, node) in tree.nodes.iter().enumerate() {
                if node.children.is_empty() && node.visits == 0 {
                    // an unexpanded leaf is pending at most once
                    assert!(node.virtual_visits <= 1, "{fen}: node {i}");
                }
            }
        }
        assert!(
            pending.len() > 4,
            "{fen}: virtual loss should spread the descents"
        );
        let distinct: std::collections::HashSet<_> = pending.iter().collect();
        assert_eq!(distinct.len(), pending.len(), "{fen}");

        for leaf in pending {
            tree.remove_virtual_visit(leaf);
        }
        assert!(tree.nodes.iter().all(|n| n.virtual_visits == 0), "{fen}");
        assert_eq!(tree_fingerprint(&tree), fingerprint, "{fen}");
    }
}

/// V4. Virtual loss is a loss for the player choosing the move, at either colour's turn.
#[test]
fn v4_virtual_loss_is_a_loss_for_the_side_choosing_the_move() {
    for fen in SEARCH_FENS {
        let mut tree = search(fen, 200, StubValue::Material, StubPolicy::Uniform);
        let stm = tree.board.board().side_to_move();
        let s = tree.settings;
        let child = tree.nodes[0]
            .children
            .clone()
            .find(|&c| tree.nodes[c].visits > 2)
            .expect("a visited root child");
        let totals = |t: &Tree| {
            let e = t.nodes[child].total_evaluation;
            [e.value, e.wdl.w, e.wdl.d, e.wdl.l, e.moves_left].map(f32::to_bits)
        };
        let total_before = totals(&tree);

        // W - L of the child from the side to move at the root, recomputed from the stored
        // White-absolute totals without `to_relative`
        let abs = tree.nodes[child].total_evaluation.wdl;
        let w_pov = match stm {
            Color::White => abs.w - abs.l,
            Color::Black => abs.l - abs.w,
        };
        let n = tree.nodes[child].visits as f32;
        let rel = tree.nodes[child].total_evaluation.to_relative(stm);
        let q0 = tree.nodes[child].get_q_val(s, rel, 0.0);
        assert!(close(q0, w_pov / n, 1e-5), "{fen}: {q0} vs {}", w_pov / n);
        let parent_n = tree.nodes[0].visits;
        let puct0 = tree.nodes[child].puct_formula(parent_n, 0.0, 0.0, stm, s);

        for vv in 1..=3u32 {
            tree.add_virtual_visit(child);
            let rel = tree.nodes[child].total_evaluation.to_relative(stm);
            let q = tree.nodes[child].get_q_val(s, rel, 0.0);
            let expected = (w_pov - vv as f32) / (n + vv as f32);
            assert!(
                close(q, expected, 1e-5),
                "{fen} vv={vv}: Q {q}, expected {expected}"
            );
            assert!(q < q0, "{fen} vv={vv}: virtual loss raised Q for {stm:?}");
            let puct = tree.nodes[child].puct_formula(
                tree.nodes[0].visits + tree.nodes[0].virtual_visits,
                0.0,
                0.0,
                stm,
                s,
            );
            assert!(
                puct < puct0,
                "{fen} vv={vv}: virtual loss raised PUCT for {stm:?}"
            );
            assert_eq!(totals(&tree), total_before, "{fen}");
        }
        for _ in 1..=3 {
            tree.remove_virtual_visit(child);
        }
    }
}

// ---- first-play urgency --------------------------------------------------------------------

/// F1. A relative FPU gives an unvisited child the parent's mean W - L from the point of view of
/// the side choosing the child, plus the offset, whichever colour is to move.
#[test]
fn f1_relative_fpu_is_the_parents_value_for_the_side_to_move() {
    // White is a queen up in both positions; only the side to move differs
    for (fen, sign) in [
        ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 1.0),
        ("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", -1.0),
    ] {
        let tree = search(fen, 60, StubValue::Material, StubPolicy::Uniform);
        let mut s = tree.settings;
        s.fpu = FPUSettings {
            root_fpu: FpuMode::Relative(-0.1),
            children_fpu: FpuMode::Relative(-0.1),
        };
        let stm = tree.board.board().side_to_move();
        // White-absolute totals, so no `to_relative` in the expected value
        let abs = tree.nodes[0].total_evaluation.wdl;
        let white_q = (abs.w - abs.l) / tree.nodes[0].visits as f32;
        assert!(white_q > 0.1, "{fen}: White should be winning, got {white_q}");

        let parent_q = tree.nodes[0].mean_q(stm, s);
        assert!(close(parent_q, sign * white_q, 1e-5), "{fen}");
        let unvisited = crate::mcts_trainer::Node::new(0.0, Some(0), None);
        let q = unvisited.puct_formula(tree.nodes[0].visits, 0.0, parent_q, stm, s);
        assert!(close(q, sign * white_q - 0.1, 1e-5), "{fen}: {q}");
    }
}

/// F2. With a relative FPU a search goes deeper: it no longer has to try every reply at a node
/// that scores below a fixed optimistic FPU before it may follow the best one.
#[test]
fn f2_relative_fpu_does_not_widen_every_node() {
    let widened = |children_fpu: FpuMode| {
        let bs = BoardStack::new(Board::default());
        let mut s = settings(TypeRequest::NonTrainerSearch, 800);
        s.fpu.children_fpu = children_fpu;
        let mut tree = Tree::new(bs, s);
        let sender = spawn_stub(StubValue::Material, StubPolicy::Marked);
        let mut cache = new_cache();
        futures::executor::block_on(async {
            while tree.nodes[0].visits < 800 {
                tree.step(&sender, std::time::Instant::now(), 1, &mut cache).await;
            }
        });
        // share of the replies tried at the root's most visited child
        let top = tree.nodes[0].children.clone();
        let top = top.max_by_key(|&c| tree.nodes[c].visits).unwrap();
        let replies = tree.nodes[top].children.clone();
        let tried = replies.clone().filter(|&c| tree.nodes[c].visits > 0).count();
        tried as f32 / replies.len() as f32
    };
    let fixed = widened(FpuMode::Fixed(0.5));
    let relative = widened(FpuMode::Relative(0.0));
    assert_eq!(fixed, 1.0);
    assert!(relative < 1.0, "relative FPU still tried every reply");
}

// ---- self-play configuration ---------------------------------------------------------------

/// G1. An undecided game stops at `MAX_GAME_PLIES` and is stored as a draw by move limit.
#[test]
fn g1_long_games_stop_at_the_move_cap_as_draws() {
    assert_eq!(MAX_GAME_PLIES, 400);
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    // queens and rooks, random-ish play: some games run past the cap, none may exceed it.
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let capped = (0..200)
        .map(|_| play_selfplay_game(start, 2, &sender))
        .inspect(|sim| assert!(sim.positions.len() <= MAX_GAME_PLIES))
        .find(|sim| !sim.final_board.is_terminal())
        .expect("no game reached the move cap");
    assert_eq!(capped.positions.len(), MAX_GAME_PLIES);

    let path = std::env::temp_dir().join(format!("tzrust-cap-{}", std::process::id()));
    let mut out = BinaryOutput::new(&path, "chess").unwrap();
    out.append(&capped).unwrap();
    out.finish().unwrap();
    let (records, _, json) = read_records(&path);
    for ext in ["bin", "off", "json"] {
        let _ = std::fs::remove_file(path.with_extension(ext));
    }
    assert_eq!(json["hit_move_limit"].as_f64(), Some(1.0));
    for rec in &records {
        let z = values_at(rec, FINAL);
        assert_eq!((z.value, z.wdl.d), (0.0, 1.0));
    }
}

/// G2. The settings agreed for run 2.
#[test]
fn g2_run_2_self_play_settings() {
    let s = self_play_settings();
    assert_eq!(NUM_EXECUTORS, 2);
    assert_eq!(s.max_nodes, Some(800));
    assert!(s.batch_size > 1, "virtual loss must be on");
    assert_eq!((s.alpha, s.eps), (0.3, 0.25));
    // kZero: root p^(1/1.4), children unchanged
    assert_eq!((s.pst.root_pst, s.pst.children_pst), (0.71, 1.0));
    assert_eq!(s.fpu.root_fpu, FpuMode::Fixed(1.0));
    assert_eq!(s.fpu.children_fpu, FpuMode::Relative(0.0));
    assert_eq!(TEMPERATURE_CUTOFF_PLIES, 30);
    assert_eq!(s.search_type, TypeRequest::TrainerSearch(None));
}

// ---- executor batch path -------------------------------------------------------------------

/// `n` positions along one game.
fn positions_along_a_game(n: usize) -> Vec<BoardStack> {
    let mut bs = BoardStack::new(Board::default());
    let mut positions = vec![bs.clone()];
    while positions.len() < n {
        let mut moves = Vec::new();
        bs.board().generate_moves(|m| {
            moves.extend(m);
            false
        });
        bs.play(moves[positions.len() % moves.len()]);
        positions.push(bs.clone());
    }
    positions
}

/// X1: the executor (reused buffers, one bulk copy per output) hands every request exactly the
/// outputs of its own position, across several batches through the same buffers and a partial last
/// batch. Compared with evaluating each position on its own through `eval_state`.
#[test]
fn x1_executor_returns_each_request_its_own_outputs() {
    use crate::decoder::{board_input, eval_state};
    use crate::executor::executor_main;
    use crate::mcts_trainer::Net;

    // a TorchScript network without weights: its policy output repeats the input and its value
    // output is made of partial sums of it, so every position has its own answer
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/echo_net.ts");

    let positions = positions_along_a_game(10);
    let net = Net::new(path);
    let expected: Vec<(Vec<f32>, Vec<f32>)> = positions
        .iter()
        .map(|p| {
            let (value, policy) = eval_state(convert_board(p), &net).unwrap();
            (
                Vec::try_from(value.reshape([-1])).unwrap(),
                Vec::try_from(policy.reshape([-1])).unwrap(),
            )
        })
        .collect();

    let (net_send, net_recv) = flume::unbounded::<String>();
    let (job_send, job_recv) = flume::unbounded::<Packet>();
    // batches of at most 4, so 10 requests need at least 3
    std::thread::spawn(move || executor_main(net_recv, job_recv, 4, None, None, 0));
    let receivers: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (tx, rx) = flume::bounded(1);
            let packet = Packet {
                job: board_input(p),
                resender: tx,
                id: format!("request-{i}"),
                step_size: 1,
            };
            job_send.send(packet).unwrap();
            rx
        })
        .collect();
    net_send.send(path.to_string()).unwrap();

    for (i, (rx, (value, policy))) in receivers.iter().zip(&expected).enumerate() {
        let ReturnMessage::ReturnMessage(reply) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("executor did not answer");
        let reply = reply.unwrap();
        assert_eq!(reply.id, format!("request-{i}"));
        for (got, want) in [(&reply.packet.0, value), (&reply.packet.1, policy)] {
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-3, "request {i}: {a} != {b}");
            }
        }
    }

    // the executor exits the process once its channels close, so keep them open
    std::mem::forget(net_send);
    std::mem::forget(job_send);
}

/// X2: the policy lookup table agrees with the move list, and knows no other move.
#[test]
fn x2_move_lookup_matches_the_move_list() {
    use crate::mvs::move_to_index;
    use cozy_chess::{Piece, Square};

    let promotions = [None]
        .into_iter()
        .chain(Piece::ALL.into_iter().map(Some))
        .collect::<Vec<_>>();
    let mut found = 0;
    for from in Square::ALL {
        for to in Square::ALL {
            for &promotion in &promotions {
                let mv = Move {
                    from,
                    to,
                    promotion,
                };
                let expected = get_contents().iter().position(|m| *m == mv);
                assert_eq!(move_to_index(mv), expected, "{mv}");
                found += expected.is_some() as usize;
            }
        }
    }
    assert_eq!(found, 1880);
}

/// V5. The selection score equals kZero's, written out again here from its source
/// (kz-core `zero/node.rs`, `Node::uct` and `Uct::total`, virtual loss weight 1), for every child
/// of every node while leaves are pending: Q counts each virtual visit as a loss, U counts it as
/// a visit, relative FPU is the parent's mean of finished visits.
#[test]
fn v5_selection_score_matches_kzero_while_leaves_are_pending() {
    for fen in SEARCH_FENS {
        let mut tree = search_k(fen, 200, StubValue::Material, StubPolicy::Marked, 8);
        tree.settings = crate::selfplay::self_play_settings();
        let s = tree.settings;
        let weights = s.moves_left.unwrap();
        for _ in 0..12 {
            let (leaf, bs, _) = tree.select();
            if !bs.is_terminal() {
                tree.add_virtual_visit(leaf);
            }
        }
        assert!(tree.nodes[0].virtual_visits > 4, "{fen}");

        let (mut pending, mut fresh) = (0, 0);
        for (i, parent) in tree.nodes.iter().enumerate() {
            if parent.children.is_empty() {
                continue;
            }
            let player = board_at(&tree, i).board().side_to_move();
            let sign = if player == Color::White { 1.0 } else { -1.0 };
            let wdl_sum = |n: &crate::mcts_trainer::Node| sign * (n.total_evaluation.wdl.w - n.total_evaluation.wdl.l);
            let parent_visits = parent.visits as f32;
            let parent_total = (parent.visits + parent.virtual_visits) as f32;
            let parent_moves_left = parent.total_evaluation.moves_left / parent_visits;
            let parent_value = wdl_sum(parent) / parent_visits;

            for c in parent.children.clone() {
                let child = &tree.nodes[c];
                let (complete, virt) = (child.visits as f32, child.virtual_visits as f32);
                let q = if complete + virt == 0.0 {
                    if i == 0 { 1.0 } else { parent_value }
                } else {
                    (wdl_sum(child) - virt) / (complete + virt)
                };
                let u = child.policy * (parent_total - 1.0).sqrt() / (1.0 + complete + virt);
                let m = if complete == 0.0 {
                    0.0
                } else {
                    child.total_evaluation.moves_left / complete - (parent_moves_left - 1.0)
                };
                let m = m.clamp(-weights.moves_left_clip, weights.moves_left_clip);
                let m_unit = (weights.moves_left_sharpness * m * -q).clamp(-1.0, 1.0);
                let kzero = q + 2.0 * u + weights.moves_left_weight * m_unit;

                let ours = child.puct_formula(
                    parent.visits + parent.virtual_visits,
                    parent_moves_left,
                    parent.mean_q(player, s),
                    player,
                    s,
                );
                assert!(close(ours, kzero, 1e-4), "{fen} node {c}: {ours} vs {kzero}");
                pending += (virt > 0.0) as usize;
                fresh += (complete + virt == 0.0) as usize;
            }
        }
        assert!(pending > 4 && fresh > 4, "{fen}: {pending} pending, {fresh} unvisited");
    }
}

// ---- unfinished games ----------------------------------------------------------------------

const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn unfinished_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("tzrust-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir.join("hidden").join("unfinished_games.bin")
}

fn text<T: std::fmt::Debug>(x: &T) -> String {
    format!("{x:?}") // prints every field, and f32 without loss
}

/// U1. A game saved after any number of moves is read back exactly, and playing on keeps those
/// positions and links the next one to them.
#[test]
fn u1_a_saved_game_is_resumed_exactly_where_it_stopped() {
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    let game = play_selfplay_game(STARTPOS, 8, &sender);
    let path = unfinished_path("u1");
    let (games, _) = UnfinishedGames::open(&path, 3);
    // slot 0 has no move yet, slot 2 is well into its game
    for position in &game.positions[..45.min(game.positions.len())] {
        games.record(2, position);
    }
    games.record(1, &game.positions[0]);
    assert_eq!(games.save().unwrap(), 2);

    let (_, saved) = UnfinishedGames::open(&path, 3);
    let saved: [Vec<_>; 3] = saved.try_into().unwrap();
    assert!(saved[0].is_empty());
    assert_eq!(text(&saved[1]), text(&&game.positions[..1]));
    let before = saved[2].len();
    assert_eq!(text(&saved[2]), text(&&game.positions[..before]));
    assert_eq!(before, 45.min(game.positions.len()));

    let (nps_send, _nps_recv) = flume::unbounded::<CollectorMessage>();
    let mut new_moves = 0;
    let resumed = futures::executor::block_on(DataGen { iterations: 1 }.resume_game(
        &sender,
        &nps_send,
        &settings(TypeRequest::TrainerSearch(None), 8),
        0,
        &mut new_cache(),
        None,
        None,
        saved[2].clone(),
        |_| new_moves += 1,
    ));
    assert_eq!(resumed.positions.len(), before + new_moves);
    assert_eq!(text(&&resumed.positions[..before]), text(&saved[2]));
    for pair in resumed.positions.windows(2) {
        let mut next = pair[0].board.clone();
        next.play(pair[0].played_mv);
        assert_eq!(next, pair[1].board);
    }
    assert!(resumed.final_board.is_terminal() || resumed.positions.len() == MAX_GAME_PLIES);
}

/// U2. A finished game is gone from the next save, and with fewer generators the extra games are
/// left out.
#[test]
fn u2_finished_games_are_not_saved_again() {
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    let game = play_selfplay_game(STARTPOS, 2, &sender);
    let path = unfinished_path("u2");
    let (games, _) = UnfinishedGames::open(&path, 2);
    games.record(0, &game.positions[0]);
    games.record(0, &game.positions[1]);
    games.record(1, &game.positions[0]);
    assert_eq!(games.save().unwrap(), 2);
    let (_, saved) = UnfinishedGames::open(&path, 1);
    assert_eq!(saved.iter().map(Vec::len).collect::<Vec<_>>(), [2]);

    games.clear(0);
    assert_eq!(games.save().unwrap(), 1);
    let (_, saved) = UnfinishedGames::open(&path, 2);
    assert_eq!(saved.iter().map(Vec::len).collect::<Vec<_>>(), [0, 1]);
}

/// U3. A missing, cut or foreign file gives new games, never a panic.
#[test]
fn u3_an_unusable_file_means_new_games() {
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    let game = play_selfplay_game(STARTPOS, 2, &sender);
    let path = unfinished_path("u3");
    let new = |path: &std::path::Path| {
        let (_, saved) = UnfinishedGames::open(path, 2);
        saved.len() == 2 && saved.iter().all(Vec::is_empty)
    };
    assert!(new(&path), "missing");
    let (games, _) = UnfinishedGames::open(&path, 2);
    for position in &game.positions[..2] {
        games.record(0, position);
    }
    games.save().unwrap();
    assert!(!new(&path));
    let good = std::fs::read(&path).unwrap();
    for length in 0..good.len() {
        std::fs::write(&path, &good[..length]).unwrap();
        assert!(new(&path), "cut to {length} of {} bytes", good.len());
    }
    // the first move of game 0 becomes a1a1, which is never legal
    let mut illegal = good.clone();
    let at = MOVE_OFFSET;
    illegal[at] = 0;
    illegal[at + 1] = 0;
    std::fs::write(&path, &illegal).unwrap();
    assert!(new(&path), "illegal move");
    std::fs::write(&path, [&good[..], &[0]].concat()).unwrap();
    assert!(new(&path), "extra bytes");
}

/// U4. Games just read back are saved again even before they get a new move.
#[test]
fn u4_resumed_games_survive_another_stop() {
    let sender = spawn_stub(StubValue::Constant, StubPolicy::Uniform);
    let game = play_selfplay_game(STARTPOS, 2, &sender);
    let path = unfinished_path("u4");
    let (games, _) = UnfinishedGames::open(&path, 2);
    games.record(1, &game.positions[0]);
    games.save().unwrap();
    let before = std::fs::read(&path).unwrap();
    let (games, _) = UnfinishedGames::open(&path, 2);
    assert_eq!(games.save().unwrap(), 1);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

// ---- T: playing on a clock (UCI and Lichess) -------------------------------------------------

/// A network that takes `latency` for every batch, whatever its size, like a GPU does for small
/// batches. Each batch is everything that is queued when it starts.
fn spawn_slow_stub(latency: std::time::Duration, policy: StubPolicy) -> flume::Sender<Packet> {
    let (send, recv) = flume::unbounded::<Packet>();
    std::thread::spawn(move || {
        while let Ok(first) = recv.recv() {
            let batch: Vec<Packet> = std::iter::once(first).chain(recv.try_iter()).collect();
            std::thread::sleep(latency);
            for packet in batch {
                let (head, logits) = stub_outputs(&packet.job, StubValue::Material, policy);
                let _ = packet
                    .resender
                    .send(ReturnMessage::ReturnMessage(Ok(ReturnPacket {
                        packet: (head.to_vec(), logits),
                        id: packet.id,
                    })));
            }
        }
    });
    send
}

/// Searches `fen` for `budget_ms` with up to `leaves` leaves at once; returns the visits and the
/// time taken.
fn timed_search(fen: &str, budget_ms: u64, leaves: usize, stop_early: bool) -> (u32, std::time::Duration) {
    use crate::mcts::{get_move_timed, TimeLimit};
    use std::time::{Duration, Instant};
    let mut settings = settings(TypeRequest::NonTrainerSearch, 1_000_000);
    settings.batch_size = leaves;
    let start = Instant::now();
    let limit = TimeLimit {
        start,
        budget: Duration::from_millis(budget_ms),
        stop_early,
    };
    let (_, _, _, _, visits) = futures::executor::block_on(get_move_timed(
        BoardStack::new(Board::from_fen(fen, false).unwrap()),
        spawn_slow_stub(Duration::from_millis(10), StubPolicy::Uniform),
        settings,
        Some(limit),
        None,
        &mut new_cache(),
    ));
    (visits, start.elapsed())
}

const QUIET_FEN: &str = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";

/// T1. The time budget alone ends a search on a clock: it is used, and not overrun.
#[test]
fn t1_a_timed_search_uses_its_time_and_stops_in_time() {
    let (visits, time) = timed_search(QUIET_FEN, 400, 1, false);
    assert!(time.as_millis() >= 300, "stopped after {time:?} of 400 ms");
    assert!(time.as_millis() <= 450, "took {time:?} of 400 ms");
    // the old rule, 100 visits per second of budget, would have stopped at 40 or earlier
    assert!(visits > 10, "{visits} visits");
}

/// T2. With many leaves at once, a search makes many more visits in the same time.
#[test]
fn t2_parallel_leaves_multiply_the_visits_in_the_same_time() {
    let (one, _) = timed_search(QUIET_FEN, 400, 1, false);
    let (many, _) = timed_search(QUIET_FEN, 400, 512, false);
    assert!(many > 5 * one, "{many} visits with 512 leaves, {one} with 1");
}

/// T3. The leaves in flight grow with the tree: a large share of a small tree would be guesses.
#[test]
fn t3_leaves_in_flight_grow_with_the_tree() {
    use crate::mcts::leaves_in_flight;
    assert_eq!(leaves_in_flight(5_000, 1), 1, "1 leaf is sequential search at any size");
    assert!(leaves_in_flight(1, 2048) <= 8);
    assert!(leaves_in_flight(400, 2048) <= 200);
    assert_eq!(leaves_in_flight(1_000_000, 2048), 2048);
    let mut last = 0;
    for visits in 0..20_000 {
        let leaves = leaves_in_flight(visits, 2048);
        assert!((1..=2048).contains(&leaves) && leaves >= last);
        last = leaves;
    }
}

/// T4. A forced move is played at once, and a search ends when no other move can catch up.
#[test]
fn t4_a_settled_search_stops_early() {
    let (_, time) = timed_search(QUIET_FEN, 300, 1, true);
    assert!(time.as_millis() >= 200, "nothing is settled, but it stopped after {time:?}");
    // White mates with Ra8: once that has most visits, the rest of the time cannot change it
    let (_, time) = timed_search("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1", 600, 1, true);
    assert!(time.as_millis() < 500, "a mate in one took {time:?}");
    // the king in the corner has one legal move
    let (_, time) = timed_search("k7/8/8/8/8/8/r7/7K w - - 0 1", 2_000, 1, true);
    assert!(time.as_millis() < 500, "one legal move took {time:?}");
}

/// T6. One slow evaluation (a new network warms up on the same GPU) does not end a search that has
/// time left.
#[test]
fn t6_one_slow_step_does_not_end_the_search() {
    use crate::mcts::{get_move_timed, TimeLimit};
    use std::time::{Duration, Instant};
    let (send, recv) = flume::unbounded::<Packet>();
    std::thread::spawn(move || {
        for (i, packet) in recv.iter().enumerate() {
            std::thread::sleep(Duration::from_millis(if i == 20 { 400 } else { 10 }));
            let (head, logits) = stub_outputs(&packet.job, StubValue::Material, StubPolicy::Uniform);
            let packet_out = (head.to_vec(), logits);
            let reply = ReturnPacket { packet: packet_out, id: packet.id };
            let _ = packet.resender.send(ReturnMessage::ReturnMessage(Ok(reply)));
        }
    });
    let start = Instant::now();
    let limit = TimeLimit { start, budget: Duration::from_millis(1000), stop_early: false };
    futures::executor::block_on(get_move_timed(
        BoardStack::new(Board::from_fen(QUIET_FEN, false).unwrap()),
        send,
        settings(TypeRequest::NonTrainerSearch, 1_000_000),
        Some(limit),
        None,
        &mut new_cache(),
    ));
    let time = start.elapsed();
    assert!(time.as_millis() >= 900, "stopped after {time:?} of 1 s");
    assert!(time.as_millis() <= 1050, "took {time:?} of 1 s");
}

/// T5. The time for one move: a share of the clock plus most of the increment, and never so much
/// that the clock could run out, also when the increment is larger than the clock.
#[test]
fn t5_time_budget_is_a_safe_share_of_the_clock() {
    use crate::uci::time_budget;
    // 1+0 and 3+2, 30 moves to go; of each move's share, 50 ms pass outside the search
    assert_eq!(time_budget(60_000, 0, 30, 50).as_millis(), 1_950);
    assert_eq!(time_budget(180_000, 2_000, 30, 50).as_millis(), 7_450);
    for clock in [0, 1, 20, 60, 100, 500, 1_000, 10_000, 600_000] {
        for increment in [0, 1_000, 30_000] {
            for moves_to_go in [0, 1, 2, 30] {
                let budget = time_budget(clock, increment, moves_to_go, 50).as_millis() as u64;
                let left = clock.saturating_sub(50);
                assert!(
                    budget <= left.max(1),
                    "{budget} ms of {clock}+{increment}, {moves_to_go} moves to go"
                );
            }
        }
    }
}
