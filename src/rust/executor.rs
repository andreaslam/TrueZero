use crate::{
    boardmanager::BoardStack,
    debug_print,
    decoder::{board_input, eval_state, eval_state_on_device, softmax, INPUT_LEN},
    mcts_trainer::{Net, NetSource},
    selfplay::CollectorMessage,
    utils::TimeStampDebugger,
};

use cozy_chess::Board;
use crossbeam::thread;

use flume::{Receiver, RecvError, Selector, Sender};
use rand::seq::SliceRandom;

use std::{
    cell::Cell,
    cmp::min,
    collections::VecDeque,
    panic::{catch_unwind, AssertUnwindSafe},
    process,
    time::{Duration, Instant},
};
use tch::{Device, Kind, Tensor};

pub const TEMP_NETWORK_PREFIX: &str = "tz_temp_net_";

pub struct Packet {
    /// One position's network input, `INPUT_LEN` floats (see `decoder::board_input`).
    pub job: Vec<f32>,
    pub resender: Sender<ReturnMessage>,
    pub id: String,
    /// On the first request of a search step: how many requests the step sends. 0 on the others.
    pub step_size: usize,
}

pub struct ExecutorPacket {
    pub job: VecDeque<Vec<f32>>,
    pub resenders: VecDeque<Sender<ReturnMessage>>,
    pub id: VecDeque<String>,
    /// How long taking this batch from the request queue took, and how many requests it left there.
    pub collect_time: Duration,
    pub left_queued: usize,
}

pub struct ReturnPacket {
    /// (value head row, policy head row) for this position, as raw network outputs.
    pub packet: (Vec<f32>, Vec<f32>),
    pub id: String,
}

pub enum Message {
    NewNetwork(Result<NetSource, RecvError>),
    /// A network that was loaded and warmed up on another thread; `None` if that failed.
    WarmNetwork(Option<Box<WarmNet>>),
    JobTensor(Result<Packet, RecvError>), // (converted) tensor from mcts search that needs NN evaluation
    JobTensorExecutor(Result<ExecutorPacket, RecvError>), // (converted) tensor from mcts search that needs NN evaluation

    StopServer, // end the executor process
}

pub enum ReturnMessage {
    ReturnMessage(Result<ReturnPacket, RecvError>),
}

fn handle_new_graph(
    network: &mut Option<Net>,
    graph: Option<NetSource>,
    _thread_name: &str,
    id: usize,
) {
    debug_print!("{}: loading new net", _thread_name);

    if let Some(network) = network.take() {
        drop(network)
    }

    *network = graph.map(|graph| Net::load(&graph, Some(id)));
}

/// Backup flush: the longest `collect_batch` keeps taking queued requests after the first one.
/// Normally the queue empties (or the batch fills) long before this; it only bounds the wait
/// of the first request if requests kept arriving as fast as they are taken. It is checked
/// against the clock, never slept on, so it adds no OS timer tick.
///
/// It must leave a full self-play batch (2048) time to be taken even when each request is slow to
/// take: at 10 ms, anything over ~5 us per request cut batches short while requests were queued.
/// Collecting runs while the previous batch is on the GPU, so this does not hold the GPU up.
pub const MAX_COLLECT_TIME: Duration = Duration::from_millis(50);

/// Takes the next batch of requests from `receiver` without any timed wait.
///
/// Blocks until at least one request is queued, then also takes every request already
/// queued, up to `max_batch_size`, and returns at once. It never waits for requests that
/// have not arrived yet: a timed wait for stragglers costs at least one OS timer tick on
/// Windows (`recv_timeout` rounds up to whole milliseconds and the default tick is
/// ~15.6 ms), which capped single-game search (UCI, Lichess) at ~64 evaluations per second.
/// Under load batches still grow, because requests queue up while the executor is busy.
/// As a backup, collection also stops `MAX_COLLECT_TIME` after the first request.
///
/// Returns `None` once every sender is dropped and nothing is left in the queue.
pub fn collect_batch<T>(receiver: &Receiver<T>, max_batch_size: usize) -> Option<Vec<T>> {
    collect_batch_timed(receiver, max_batch_size).map(|(batch, _)| batch)
}

/// [`collect_batch`], with the time spent taking requests after the first one arrived.
fn collect_batch_timed<T>(
    receiver: &Receiver<T>,
    max_batch_size: usize,
) -> Option<(Vec<T>, Duration)> {
    let first = receiver.recv().ok()?;
    let start = Instant::now();
    let batch = collect_rest(receiver, first, max_batch_size, start + MAX_COLLECT_TIME);
    Some((batch, start.elapsed()))
}

/// Builds a batch from `first` plus whatever is already queued, up to `max_batch_size`,
/// stopping at `deadline` (the backup flush). `first` is always included.
fn collect_rest<T>(
    receiver: &Receiver<T>,
    first: T,
    max_batch_size: usize,
    deadline: Instant,
) -> Vec<T> {
    let mut batch = Vec::with_capacity(max_batch_size.clamp(1, 1024));
    batch.push(first);
    while batch.len() < max_batch_size && Instant::now() < deadline {
        match receiver.try_recv() {
            Ok(request) => batch.push(request),
            Err(_) => break, // empty (or disconnected): send what we have now
        }
    }
    batch
}

/// How long `collect_group` waits for the rest of a search step. The rest is already encoded and on
/// its way, so this only runs out if the search was cancelled or another executor took the rest.
const MAX_GROUP_WAIT: Duration = Duration::from_millis(10);

/// [`collect_batch`] that also keeps the requests of one search step together: they are sent one
/// after the other, so without this the collector wakes on the first ones, and the network runs
/// once for them and again for the rest. It spins instead of sleeping, as a sleep takes at least
/// one timer tick on Windows.
fn collect_group(receiver: &Receiver<Packet>, max_batch_size: usize) -> Option<Vec<Packet>> {
    let mut batch = collect_batch(receiver, max_batch_size)?;
    // several games send at the same time, so count what their steps announced
    let mut announced: usize = batch.iter().map(|packet| packet.step_size).sum();
    let mut last_arrival = Instant::now();
    while batch.len() < max_batch_size.min(announced)
        && last_arrival.elapsed() < MAX_GROUP_WAIT
    {
        match receiver.try_recv() {
            Ok(packet) => {
                announced += packet.step_size;
                batch.push(packet);
                last_arrival = Instant::now();
            }
            Err(_) => std::thread::yield_now(),
        }
    }
    Some(batch)
}

fn handle_requests(
    handler_send: Sender<ExecutorPacket>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
    collect: impl Fn(&Receiver<Packet>, usize) -> Option<(Vec<Packet>, Duration)>,
) {
    // `handler_send` holds one batch, so while the network is busy evaluating, new requests
    // queue up in `tensor_receiver` and the next batch takes all of them at once.
    while let Some((batch, collect_time)) = collect(&tensor_receiver, max_batch_size) {
        let mut pack = ExecutorPacket {
            job: VecDeque::with_capacity(batch.len()),
            resenders: VecDeque::with_capacity(batch.len()),
            id: VecDeque::with_capacity(batch.len()),
            collect_time,
            left_queued: tensor_receiver.len(),
        };
        for job in batch {
            pack.job.push_back(job.job);
            pack.resenders.push_back(job.resender);
            pack.id.push_back(job.id);
        }
        debug_print!("Executor: sending a batch of {}", pack.job.len());
        if handler_send.send(pack).is_err() {
            break;
        }
    }
}

/// Host-side buffers reused for every batch, so evaluating a batch allocates no large host memory
/// (Lc0's CUDA backend does the same). On CUDA they are pinned, so copies to and from the GPU go
/// straight to and from them.
pub struct BatchBuffers {
    capacity: usize,
    /// `[capacity, INPUT_LEN]`
    input: Tensor,
    /// `[capacity, value width]` and `[capacity, policy width]`, created on the first batch, when
    /// the widths of the network's outputs are known.
    outputs: Option<(Tensor, Tensor)>,
    device: Device,
}

impl BatchBuffers {
    pub fn new(capacity: usize, device: Device) -> Self {
        BatchBuffers {
            capacity,
            input: Self::host_buffer(capacity, INPUT_LEN, device),
            outputs: None,
            device,
        }
    }

    fn host_buffer(rows: usize, width: usize, device: Device) -> Tensor {
        let t = Tensor::zeros([rows as i64, width as i64], (Kind::Float, Device::Cpu));
        match device {
            Device::Cuda(_) => t.pin_memory(device),
            _ => t,
        }
    }

    /// Copies the inputs into the start of the input buffer and returns a view of the filled rows.
    pub fn fill_input(&mut self, inputs: &[Vec<f32>]) -> Tensor {
        assert!(inputs.len() <= self.capacity, "batch larger than buffers");
        // Safety: `input` is a contiguous f32 CPU buffer owned by this struct, and the views
        // handed out for the previous batch are gone (the network has finished with them).
        let buf = unsafe {
            std::slice::from_raw_parts_mut(self.input.data_ptr() as *mut f32, self.input.numel())
        };
        for (row, input) in buf.chunks_exact_mut(INPUT_LEN).zip(inputs) {
            row.copy_from_slice(input);
        }
        self.input
            .narrow(0, 0, inputs.len() as i64)
            .reshape([-1, 21, 8, 8])
    }

    /// Copies the network outputs for `n` positions into the output buffers and returns them as
    /// flat row-major slices.
    pub fn read_outputs(&mut self, value: &Tensor, policy: &Tensor, n: usize) -> (&[f32], &[f32]) {
        let value = value.reshape([n as i64, -1]);
        let policy = policy.reshape([n as i64, -1]);
        let (vw, pw) = (value.size()[1], policy.size()[1]);
        let fits = matches!(&self.outputs, Some((v, p)) if v.size()[1] == vw && p.size()[1] == pw);
        if !fits {
            self.outputs = Some((
                Self::host_buffer(self.capacity, vw as usize, self.device),
                Self::host_buffer(self.capacity, pw as usize, self.device),
            ));
        }
        let (v_buf, p_buf) = self.outputs.as_ref().unwrap();
        // copy_ also converts the kind, so half-precision outputs land as f32
        v_buf.narrow(0, 0, n as i64).copy_(&value);
        p_buf.narrow(0, 0, n as i64).copy_(&policy);
        // Safety: contiguous f32 CPU buffers of `capacity` rows, borrowed for as long as `self`.
        unsafe {
            (
                std::slice::from_raw_parts(v_buf.data_ptr() as *const f32, n * vw as usize),
                std::slice::from_raw_parts(p_buf.data_ptr() as *const f32, n * pw as usize),
            )
        }
    }
}

/// The largest difference in any decoded output (value, WDL, policy probabilities) that half
/// precision may cause.
const HALF_PRECISION_TOLERANCE: f32 = 0.02;

/// Largest difference between two sets of raw network outputs once decoded as the search does.
/// `None` if anything is not finite or the sizes differ.
fn output_difference(a: (&[f32], &[f32]), b: (&[f32], &[f32]), rows: usize) -> Option<f32> {
    let decode = |(value, policy): (&[f32], &[f32])| -> Vec<f32> {
        let (vw, pw) = (value.len() / rows, policy.len() / rows);
        let mut decoded = Vec::with_capacity(value.len() + policy.len());
        for row in 0..rows {
            let v = &value[row * vw..(row + 1) * vw];
            decoded.push(v[0].tanh());
            decoded.extend(softmax(&v[1..4]));
            decoded.extend(softmax(&policy[row * pw..(row + 1) * pw]));
        }
        decoded
    };
    let (a, b) = (decode(a), decode(b));
    if a.len() != b.len() || a.iter().chain(&b).any(|x| !x.is_finite()) {
        return None;
    }
    Some(a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max))
}

thread_local! {
    /// Whether autocast is on in this thread; libtorch keeps this setting per thread too.
    static AUTOCAST: Cell<bool> = const { Cell::new(false) };
}

/// Turns half precision (autocast) on or off for this thread, calling libtorch only when that is a
/// change: every call prints deprecation warnings, so `tch::autocast` around each batch floods the
/// terminal. Returns whether it called libtorch.
fn set_autocast(on: bool) -> bool {
    if AUTOCAST.get() == on {
        return false;
    }
    // Safety: plain calls that set a flag and empty libtorch's cache of converted weights.
    unsafe {
        torch_sys::at_autocast_set_enabled(on as i32);
        torch_sys::at_autocast_clear_cache();
    }
    AUTOCAST.set(on);
    true
}

/// Evaluates a batch, in half precision if asked: with autocast on CUDA, and with the network's
/// half-precision copy (`Net::has_half`) on MPS. The CPU always runs in full precision.
pub fn evaluate(input: Tensor, net: &Net, half: bool) -> anyhow::Result<(Tensor, Tensor)> {
    match net.device {
        Device::Cuda(_) => {
            set_autocast(half);
            eval_state_on_device(input, net)
        }
        Device::Mps if half => eval_state(input.to_kind(Kind::Half), net),
        _ => eval_state(input, net),
    }
}

/// Whether to run `net` in half precision: if the device and the network can, and it gives the same
/// answers as full precision on `inputs`, a real batch. Decided again for every network, since a
/// later one may overflow.
pub fn half_precision_is_safe(net: &Net, buffers: &mut BatchBuffers, inputs: &[Vec<f32>]) -> bool {
    let supported = match net.device {
        Device::Cuda(_) => true,
        Device::Mps => net.has_half(),
        _ => false,
    };
    if !supported {
        return false;
    }
    let n = inputs.len();
    let mut run = |half: bool| -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let input = buffers.fill_input(inputs);
        let (value, policy) = evaluate(input, net, half)?;
        let (value, policy) = buffers.read_outputs(&value, &policy, n);
        Ok((value.to_vec(), policy.to_vec()))
    };
    let difference = match (run(false), run(true)) {
        (Ok(full), Ok(half)) => output_difference((&full.0, &full.1), (&half.0, &half.1), n),
        (_, Err(e)) => {
            eprintln!("[Executor][Warning] half precision failed: {e}");
            None
        }
        (Err(e), _) => panic!("Evaluation failed: {e}"),
    };
    let safe = difference.is_some_and(|d| d <= HALF_PRECISION_TOLERANCE);
    // not on stdout, which belongs to the protocol when a UCI engine runs this
    eprintln!(
        "[Executor] half precision {} (largest output difference {:?} over {n} positions)",
        if safe { "ON" } else { "OFF" },
        difference
    );
    safe
}

/// Where an executor's time goes, printed every `STATS_INTERVAL`: a large `waiting` share means the
/// games cannot keep the executor fed, a large `unpack` or `free` share means the CPU side is holding
/// it up. A small mean batch with many requests left queued means collecting is too slow.
struct ExecutorStats {
    start: Instant,
    batches: usize,
    evals: usize,
    waiting: Duration,
    network: Duration,
    unpack: Duration,
    /// Giving the memory of the evaluated inputs back to the allocator.
    free: Duration,
    /// Totals over the batches; collecting happens on another thread, alongside the rest.
    collect: Duration,
    left_queued: usize,
}

const STATS_INTERVAL: Duration = Duration::from_secs(30);

impl ExecutorStats {
    fn new() -> Self {
        ExecutorStats {
            start: Instant::now(),
            batches: 0,
            evals: 0,
            waiting: Duration::ZERO,
            network: Duration::ZERO,
            unpack: Duration::ZERO,
            free: Duration::ZERO,
            collect: Duration::ZERO,
            left_queued: 0,
        }
    }

    fn print_if_due(&mut self, executor_id: usize) {
        let elapsed = self.start.elapsed();
        if elapsed < STATS_INTERVAL || self.batches == 0 {
            return;
        }
        let share = |t: Duration| 100.0 * t.as_secs_f64() / elapsed.as_secs_f64();
        println!(
            "[Executor {executor_id}] {:.0} evals/s, mean batch {}, waiting {:.0}%, network {:.0}%, unpack {:.0}%, free {:.0}% | collect {:.1} ms, {} left queued",
            self.evals as f64 / elapsed.as_secs_f64(),
            self.evals / self.batches,
            share(self.waiting),
            share(self.network),
            share(self.unpack),
            share(self.free),
            1e3 * self.collect.as_secs_f64() / self.batches as f64,
            self.left_queued / self.batches,
        );
        *self = Self::new();
    }
}

/// Batch sizes a new network is warmed up with, next to the largest batch.
const WARM_UP_SIZES: [usize; 5] = [1, 2, 8, 64, 512];
/// Runs of each batch size during the warm-up: at least, and at most.
const WARM_UP_PASSES: (usize, usize) = (4, 12);

/// Calls `run` for every batch size until the last two runs of each took about as long as its
/// fastest one. The first runs of a network can take seconds (libtorch analyses and compiles it on
/// its first runs, separately for full and half precision), which loses a fast game.
fn warm_up_until_steady(sizes: &[usize], mut run: impl FnMut(usize) -> Duration) {
    let steady = |times: &Vec<Duration>| {
        let fastest = times.iter().min().copied().unwrap_or_default();
        // other programs also use the GPU, so small differences say nothing
        let limit = fastest * 3 + Duration::from_millis(20);
        times.iter().rev().take(2).all(|&time| time <= limit)
    };
    let mut times = vec![Vec::new(); sizes.len()];
    for pass in 1..=WARM_UP_PASSES.1 {
        for (&size, times) in sizes.iter().zip(&mut times) {
            times.push(run(size));
        }
        if pass >= WARM_UP_PASSES.0 && times.iter().all(steady) {
            return;
        }
    }
}

/// A network that already answers as fast as it will, with its buffers and precision.
pub struct WarmNet {
    net: Net,
    buffers: BatchBuffers,
    half: bool,
}

impl WarmNet {
    fn load(source: &NetSource, max_batch_size: usize, executor_id: usize) -> Self {
        let net = Net::load(source, Some(executor_id));
        let mut buffers = BatchBuffers::new(max_batch_size, net.device);
        let positions = warm_up_positions(max_batch_size);
        let sample = &positions[..positions.len().min(64)];
        let half = half_precision_is_safe(&net, &mut buffers, sample);

        // a CPU is slow on large batches, and gains nothing from them here
        let largest = match net.device {
            Device::Cpu => max_batch_size.min(8),
            _ => max_batch_size,
        };
        let mut sizes: Vec<usize> = WARM_UP_SIZES.into_iter().filter(|&n| n < largest).collect();
        sizes.push(largest);
        let mut warm = WarmNet { net, buffers, half };
        warm_up_until_steady(&sizes, |size| warm.run(&positions[..size]));
        warm
    }

    /// Evaluates `inputs`, drops the answers and returns the time it took.
    fn run(&mut self, inputs: &[Vec<f32>]) -> Duration {
        let start = Instant::now();
        let input = self.buffers.fill_input(inputs);
        let (value, policy) = evaluate(input, &self.net, self.half).expect("Evaluation failed");
        self.buffers.read_outputs(&value, &policy, inputs.len());
        start.elapsed()
    }
}

/// The inputs of `n` positions from games of random moves.
fn warm_up_positions(n: usize) -> Vec<Vec<f32>> {
    let mut rng = rand::thread_rng();
    let mut bs = BoardStack::new(Board::default());
    let mut inputs = Vec::with_capacity(n);
    while inputs.len() < n {
        if bs.is_terminal() {
            bs = BoardStack::new(Board::default());
        }
        inputs.push(board_input(&bs));
        let mut moves = Vec::new();
        bs.board().generate_moves(|m| {
            moves.extend(m);
            false
        });
        bs.play(*moves.choose(&mut rng).expect("the game is not over"));
    }
    inputs
}

pub fn executor_main(
    net_receiver: Receiver<String>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
    evals_per_sec_sender: Option<Sender<CollectorMessage>>,
    executor_ready_sender: Option<Sender<bool>>,
    executor_id: usize,
) {
    run_executor(
        net_receiver,
        tensor_receiver,
        max_batch_size,
        evals_per_sec_sender,
        executor_ready_sender,
        executor_id,
        false,
    )
}

/// [`executor_main`] for games against a clock. A new network is loaded and warmed up on another
/// thread while the old one keeps answering, and `executor_ready_sender` gets `true` only once the
/// new one answers at full speed. It gets `false` if the network could not be used; the old one
/// then stays. The requests of one search step are evaluated as one batch.
pub fn executor_main_prewarmed(
    net_receiver: Receiver<NetSource>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
    evals_per_sec_sender: Option<Sender<CollectorMessage>>,
    executor_ready_sender: Sender<bool>,
    executor_id: usize,
) {
    run_executor(
        net_receiver,
        tensor_receiver,
        max_batch_size,
        evals_per_sec_sender,
        Some(executor_ready_sender),
        executor_id,
        true,
    )
}

fn run_executor<N: Into<NetSource>>(
    net_receiver: Receiver<N>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
    evals_per_sec_sender: Option<Sender<CollectorMessage>>,
    executor_ready_sender: Option<Sender<bool>>,
    executor_id: usize,
    prewarm: bool,
) {
    let mut graph_disconnected = false;
    let mut network: Option<Net> = None;
    let thread_name = std::thread::current()
        .name()
        .unwrap_or("unnamed-executor")
        .to_owned();

    let mut waiting_for_batch_debugger = TimeStampDebugger::create_debug();
    let mut packing_time_debugger = TimeStampDebugger::create_debug();
    let mut evaluation_time_taken_debugger = TimeStampDebugger::create_debug();

    let (handler_send, handler_recv) = flume::bounded::<ExecutorPacket>(1);
    let mut buffers: Option<BatchBuffers> = None;
    let mut half_precision: Option<bool> = None; // checked on each network's first batch
    let mut stats = ExecutorStats::new();
    // with `prewarm`: the network being warmed up arrives here
    let (warm_send, warm_recv) = flume::bounded::<Option<Box<WarmNet>>>(1);
    let mut warming_up = false;

    thread::scope(|s| {
        let _ = s
            .builder()
            .name(format!("executor-wait-{}", executor_id).to_string())
            .spawn(move |_| {
                if prewarm {
                    let collect = |receiver: &Receiver<Packet>, max_batch_size: usize| {
                        // the time to collect is not interesting for the few requests of a game
                        collect_group(receiver, max_batch_size).map(|batch| (batch, Duration::ZERO))
                    };
                    handle_requests(handler_send, tensor_receiver, max_batch_size, collect);
                } else {
                    handle_requests(
                        handler_send,
                        tensor_receiver,
                        max_batch_size,
                        collect_batch_timed,
                    );
                }
            })
            .unwrap();

        loop {
            let mut selector = Selector::new();
            // begin_event_with_color("waiting_for_job", CL_ORANGE);
            let wait_start = Instant::now();
            assert!(network.is_some() || warming_up || !graph_disconnected);

            if warming_up {
                selector = selector.recv(&warm_recv, |net| Message::WarmNetwork(net.unwrap()));
            } else if !graph_disconnected {
                selector = selector.recv(&net_receiver, |net| {
                    Message::NewNetwork(net.map(Into::into))
                });
                waiting_for_batch_debugger.record("waiting_for_batch", &thread_name);
            }

            if let Some(_) = network {
                selector = selector.recv(&handler_recv, Message::JobTensorExecutor);
            }

            let message = selector.wait();
            stats.waiting += wait_start.elapsed();

            match message {
                Message::StopServer => break,
                Message::NewNetwork(Ok(graph)) if prewarm => {
                    warming_up = true;
                    let warm_send = warm_send.clone();
                    s.builder()
                        .name(format!("executor-warm-up-{executor_id}"))
                        .spawn(move |_| {
                            let load = || WarmNet::load(&graph, max_batch_size, executor_id);
                            let net = catch_unwind(AssertUnwindSafe(load)).ok().map(Box::new);
                            let _ = warm_send.send(net);
                        })
                        .unwrap();
                }
                Message::WarmNetwork(warm) => {
                    warming_up = false;
                    let usable = warm.is_some();
                    if let Some(mut warm) = warm {
                        // libtorch keeps some GPU state per thread, so run once on this one too
                        warm.run(&warm_up_positions(1));
                        half_precision = Some(warm.half);
                        buffers = Some(warm.buffers);
                        network = Some(warm.net);
                        if evals_per_sec_sender.is_some() {
                            println!(
                                "[Executor {executor_id}] new net in use, warmed up for batches of \
                                 1 to {max_batch_size}"
                            );
                        }
                    } else {
                        eprintln!("[Executor {executor_id}] the new net could not be used");
                    }
                    if let Some(sender) = &executor_ready_sender {
                        sender.send(usable).unwrap();
                    }
                }
                Message::NewNetwork(Ok(graph)) => {
                    handle_new_graph(&mut network, Some(graph), &thread_name, executor_id);
                    half_precision = None;
                    if evals_per_sec_sender.is_some() {
                        let folded = network.as_ref().is_some_and(Net::batch_norm_folded);
                        let folded = if folded { "folded" } else { "NOT folded" };
                        println!("[Executor {executor_id}] new net, BatchNorm {folded}");
                    }
                    match executor_ready_sender {
                        Some(ref sender) => sender.send(true).unwrap(),
                        None => {}
                    }
                }
                Message::JobTensor(_) => {}
                Message::JobTensorExecutor(job) => {
                    let job = job.expect("JobTensor should be available");
                    let mut input_vec = job.job;
                    let mut id_vec = job.id;
                    let mut output_senders = job.resenders;

                    let network = network.as_mut().expect("Network should be available");
                    let batch_size = input_vec.len();
                    let buffers = match &mut buffers {
                        Some(b) if b.device == network.device => b,
                        slot => slot.insert(BatchBuffers::new(max_batch_size, network.device)),
                    };
                    let inputs = &*input_vec.make_contiguous();

                    evaluation_time_taken_debugger.reset();
                    let network_start = Instant::now();
                    let half = *half_precision
                        .get_or_insert_with(|| half_precision_is_safe(network, buffers, inputs));
                    let (board_eval, policy) =
                        evaluate(buffers.fill_input(inputs), network, half)
                            .expect("Evaluation failed");
                    let (board_eval, policy) =
                        buffers.read_outputs(&board_eval, &policy, batch_size);
                    let value_width = board_eval.len() / batch_size;
                    let policy_width = policy.len() / batch_size;
                    let unpack_start = Instant::now();
                    stats.network += unpack_start - network_start;
                    evaluation_time_taken_debugger.record("evaluation_time_taken", &thread_name);
                    evaluation_time_taken_debugger.reset();
                    match evals_per_sec_sender {
                        Some(ref sender) => {
                            // never wait here: a collector busy writing a file must not
                            // hold up the GPU for a statistic
                            let _ = sender
                                .try_send(CollectorMessage::ExecutorStatistics(batch_size));
                        }
                        None => {}
                    }

                    packing_time_debugger.reset();
                    for i in 0..batch_size {
                        let sender: Sender<ReturnMessage> = output_senders
                            .pop_front()
                            .expect("There should be a sender for each job");
                        let id = id_vec
                            .pop_front()
                            .expect("There should be an ID for each job");
                        let result = (
                            board_eval[i * value_width..(i + 1) * value_width].to_vec(),
                            policy[i * policy_width..(i + 1) * policy_width].to_vec(),
                        );
                        let return_pack = ReturnPacket { packet: result, id };
                        if sender
                            .send(ReturnMessage::ReturnMessage(Ok(return_pack)))
                            .is_err()
                        {
                            debug_print!(
                                "Executor: search request was cancelled before the result arrived"
                            );
                        }
                    }

                    packing_time_debugger.record("packing_time", &thread_name);
                    stats.batches += 1;
                    stats.evals += batch_size;
                    let free_start = Instant::now();
                    stats.unpack += free_start - unpack_start;
                    drop(input_vec);
                    stats.free += free_start.elapsed();
                    stats.collect += job.collect_time;
                    stats.left_queued += job.left_queued;
                    if evals_per_sec_sender.is_some() {
                        stats.print_if_due(executor_id);
                    }

                    waiting_for_batch_debugger.reset();
                    packing_time_debugger.reset();
                }
                Message::NewNetwork(Err(RecvError::Disconnected)) => {
                    graph_disconnected = true;
                    if network.is_none() {
                        break;
                    }
                }
            }
        }

        process::exit(0)
    })
    .unwrap();
}

pub fn executor_static(
    net_path: impl Into<NetSource>,
    tensor_receiver: Receiver<Packet>, // receive tensors from mcts
    ctrl_receiver: Receiver<Message>,  // receive control messages
    num_threads: usize,
) {
    let max_batch_size = min(1024, num_threads);
    let mut network: Option<Net> = None;
    let thread_name = std::thread::current()
        .name()
        .unwrap_or("unnamed-executor")
        .to_owned();

    let (handler_send, handler_recv) = flume::bounded::<ExecutorPacket>(1);

    handle_new_graph(&mut network, Some(net_path.into()), thread_name.as_str(), 0); // TODO maybe pass an option to use either/both GPUs? and not hardcode static GPU to 1 GPU only?

    let _ = thread::scope(|s| {
        s.builder()
            .name(format!("executor-wait-{}", 0).to_string()) // TODO placeholder
            .spawn(move |_| {
                handle_requests(
                    handler_send,
                    tensor_receiver,
                    max_batch_size,
                    collect_batch_timed,
                );
            })
            .unwrap();

        loop {
            let mut selector = Selector::new();

            // register all receivers in the selector
            selector = selector.recv(&handler_recv, Message::JobTensorExecutor);
            selector = selector.recv(&ctrl_receiver, |_| Message::StopServer);
            let message = selector.wait();
            match message {
                Message::StopServer => {
                    break;
                }
                Message::NewNetwork(_) => {
                    unreachable!(); // handle new network message if needed
                }
                Message::JobTensor(_) | Message::WarmNetwork(_) => {}
                Message::JobTensorExecutor(job) => {
                    let job = job.expect("JobTensor should be available");
                    let network = network.as_mut().expect("Network should be available");
                    let mut input_vec = job.job;
                    let mut id_vec = job.id;
                    let mut output_senders = job.resenders;

                    let batch_size = min(max_batch_size, input_vec.len());
                    let flat = input_vec.make_contiguous()[..batch_size].concat();
                    let (board_eval, policy) =
                        eval_state(Tensor::from_slice(&flat), network).expect("Evaluation failed");
                    let to_vec = |t: Tensor| {
                        Vec::<f32>::try_from(t.to_kind(Kind::Float).reshape([-1])).unwrap()
                    };
                    let (board_eval, policy) = (to_vec(board_eval), to_vec(policy));
                    let value_width = board_eval.len() / batch_size;
                    let policy_width = policy.len() / batch_size;
                    for i in 0..batch_size {
                        let sender = output_senders
                            .pop_front()
                            .expect("There should be a sender for each job");
                        let id = id_vec
                            .pop_front()
                            .expect("There should be an ID for each job");
                        let result = (
                            board_eval[i * value_width..(i + 1) * value_width].to_vec(),
                            policy[i * policy_width..(i + 1) * policy_width].to_vec(),
                        );
                        let return_pack = ReturnPacket { packet: result, id };
                        if sender
                            .send(ReturnMessage::ReturnMessage(Ok(return_pack)))
                            .is_err()
                        {
                            eprintln!("Executor: result receiver dropped; discarding result.");
                        }
                    }
                    drop(input_vec.drain(0..batch_size));
                }
            }
        }
        // return the senders to avoid them being dropped and disconnected
    });
}

#[cfg(test)]
mod tests {
    use super::{
        collect_batch, collect_group, collect_rest, evaluate, executor_main_prewarmed, half_precision_is_safe, output_difference,
        set_autocast, warm_up_until_steady, BatchBuffers, Packet, ReturnMessage, INPUT_LEN,
    };
    use crate::mcts_trainer::{Net, NetSource};
    use std::{
        thread,
        time::{Duration, Instant},
    };
    use tch::{utils::has_mps, CModule, Device, Kind};

    fn fixture_net(name: &str, device: Device) -> Net {
        let path = format!("{}/../../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        let net = CModule::load_on_device(path, device).unwrap();
        Net { net, device }
    }

    /// Kind of the outputs of `net` for three positions, evaluated in half precision if asked.
    fn output_kind(net: &Net, half: bool) -> Kind {
        let mut buffers = BatchBuffers::new(4, net.device);
        let input = buffers.fill_input(&vec![vec![1.0; INPUT_LEN]; 3]);
        let (value, policy) = evaluate(input, net, half).unwrap();
        assert_eq!((value.size()[0], policy.size()[0]), (3, 3));
        assert_eq!(value.kind(), policy.kind());
        value.kind()
    }

    fn is_safe(net: &Net, input: f32) -> bool {
        let mut buffers = BatchBuffers::new(4, net.device);
        half_precision_is_safe(net, &mut buffers, &vec![vec![input; INPUT_LEN]; 3])
    }

    #[test]
    fn mps_runs_in_half_precision_when_the_net_can_and_it_is_safe() {
        if !has_mps() {
            return;
        }
        let net = fixture_net("half_net.ts", Device::Mps);
        assert_eq!(output_kind(&net, true), Kind::Half);
        assert_eq!(output_kind(&net, false), Kind::Float);
        assert!(is_safe(&net, 1.0));
        assert!(!is_safe(&net, 100.0), "overflows in half precision");
        // a net without a half-precision copy, such as nets/tz_N.pt
        assert!(!is_safe(&fixture_net("echo_net.ts", Device::Mps), 1.0));
    }

    #[test]
    fn cpu_stays_in_full_precision() {
        let net = fixture_net("half_net.ts", Device::Cpu);
        assert_eq!(output_kind(&net, true), Kind::Float);
        assert!(!is_safe(&net, 1.0));
    }

    #[test]
    fn takes_every_queued_request_in_order() {
        let (send, recv) = flume::unbounded();
        for i in 0..5 {
            send.send(i).unwrap();
        }
        assert_eq!(collect_batch(&recv, 8), Some(vec![0, 1, 2, 3, 4]));
    }

    #[test]
    fn caps_the_batch_and_leaves_the_rest_queued() {
        let (send, recv) = flume::unbounded();
        for i in 0..5 {
            send.send(i).unwrap();
        }
        assert_eq!(collect_batch(&recv, 3), Some(vec![0, 1, 2]));
        assert_eq!(collect_batch(&recv, 3), Some(vec![3, 4]));
    }

    #[test]
    fn a_lone_request_is_returned_without_waiting_for_more() {
        // one game searching with one leaf (UCI Threads 1): the sender stays alive, nothing
        // else is coming, and the request must go to the GPU at once, not after a timer tick
        let (send, recv) = flume::unbounded();
        send.send(7).unwrap();
        let start = Instant::now();
        assert_eq!(collect_batch(&recv, 256), Some(vec![7]));
        assert!(
            start.elapsed() < Duration::from_millis(5),
            "took {:?}",
            start.elapsed()
        );
        drop(send);
    }

    #[test]
    fn does_not_wait_for_requests_that_arrive_later() {
        let (send, recv) = flume::unbounded();
        send.send(1).unwrap();
        let late = send.clone();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            late.send(2).unwrap();
        });
        assert_eq!(collect_batch(&recv, 256), Some(vec![1]));
        handle.join().unwrap();
        assert_eq!(collect_batch(&recv, 256), Some(vec![2]));
        drop(send);
    }

    #[test]
    fn blocks_until_the_first_request_arrives() {
        let (send, recv) = flume::unbounded();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            send.send(9).unwrap();
            send // keep the channel open until the batch is taken
        });
        let start = Instant::now();
        assert_eq!(collect_batch(&recv, 256), Some(vec![9]));
        assert!(start.elapsed() >= Duration::from_millis(25));
        drop(handle.join().unwrap());
    }

    #[test]
    fn drains_what_is_left_then_reports_disconnection() {
        let (send, recv) = flume::unbounded();
        send.send(1).unwrap();
        send.send(2).unwrap();
        drop(send);
        assert_eq!(collect_batch(&recv, 256), Some(vec![1, 2]));
        assert_eq!(collect_batch::<i32>(&recv, 256), None);
    }

    #[test]
    fn backup_flush_stops_collecting_at_the_deadline() {
        // requests still queued when the deadline passes go in the next batch
        let (send, recv) = flume::unbounded();
        for i in 1..5 {
            send.send(i).unwrap();
        }
        let past = Instant::now() - Duration::from_millis(1);
        assert_eq!(collect_rest(&recv, 0, 256, past), vec![0]);
        assert_eq!(collect_batch(&recv, 256), Some(vec![1, 2, 3, 4]));
    }

    #[test]
    fn backup_flush_does_not_cut_a_normal_batch() {
        let (send, recv) = flume::unbounded();
        for i in 1..2048 {
            send.send(i).unwrap();
        }
        let batch = collect_rest(&recv, 0, 2048, Instant::now() + super::MAX_COLLECT_TIME);
        assert_eq!(batch.len(), 2048);
    }

    #[test]
    fn collecting_has_time_for_a_full_batch_of_slow_requests() {
        // 2048 is the self-play batch in main.rs. After two days of running, batches stopped at ~1000,
        // which is what ~10 us per request would do under the old 10 ms limit
        let per_request = super::MAX_COLLECT_TIME / 2048;
        assert!(per_request >= Duration::from_micros(20), "{per_request:?}");
    }

    #[test]
    fn autocast_is_only_touched_when_it_changes() {
        let enabled = || unsafe { torch_sys::at_autocast_is_enabled() != 0 };
        // a new network: full precision, then half precision, then the same for every batch
        let calls = [false, true, true, true, false, true, true].map(|on| {
            let called = set_autocast(on);
            assert_eq!(enabled(), on);
            called
        });
        assert_eq!(calls, [false, true, false, false, true, true, false]);
        set_autocast(false);
    }

    #[test]
    fn output_difference_compares_decoded_outputs_and_refuses_overflow() {
        let value = [0.0, 1.0, 2.0, 3.0, 40.0];
        let policy = [0.0, 1.0];
        let same = output_difference((&value, &policy), (&value, &policy), 1);
        assert_eq!(same, Some(0.0));

        // tanh(0) = 0 against tanh(0.5)
        let shifted = [0.5, 1.0, 2.0, 3.0, 40.0];
        let difference = output_difference((&value, &policy), (&shifted, &policy), 1).unwrap();
        assert!((difference - 0.5_f32.tanh()).abs() < 1e-6);

        let overflowed = [0.0, f32::INFINITY];
        assert_eq!(output_difference((&value, &policy), (&value, &overflowed), 1), None);
        let nan = [f32::NAN, 1.0, 2.0, 3.0, 40.0];
        assert_eq!(output_difference((&value, &policy), (&nan, &policy), 1), None);
    }

    /// A request and the channel its answer arrives on.
    fn request(step_size: usize) -> (Packet, flume::Receiver<ReturnMessage>) {
        let (resender, answer) = flume::bounded(1);
        let job = vec![1.0; INPUT_LEN];
        let id = String::new();
        (Packet { job, resender, id, step_size }, answer)
    }

    #[test]
    fn a_step_sent_one_request_at_a_time_becomes_one_batch() {
        let (send, recv) = flume::unbounded();
        let sender = thread::spawn(move || {
            for i in 0..20 {
                send.send(request(if i == 0 { 20 } else { 0 }).0).unwrap();
                let start = Instant::now();
                while start.elapsed() < Duration::from_micros(100) {} // slower than the collector
            }
            send
        });
        assert_eq!(collect_group(&recv, 256).unwrap().len(), 20);
        drop(sender.join().unwrap());
    }

    #[test]
    fn steps_of_two_games_sent_at_the_same_time_become_one_batch() {
        let (send, recv) = flume::unbounded();
        // the first game's step is complete while the second game is still sending
        for step_size in [5, 4, 0, 0, 0, 0] {
            send.send(request(step_size).0).unwrap();
        }
        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(1));
            for _ in 0..3 {
                send.send(request(0).0).unwrap();
            }
            send
        });
        assert_eq!(collect_group(&recv, 256).unwrap().len(), 9);
        drop(sender.join().unwrap());
    }

    #[test]
    fn a_missing_rest_of_a_step_does_not_hold_up_a_batch() {
        // the search was cancelled, or another executor took the rest
        let (send, recv) = flume::unbounded();
        send.send(request(8).0).unwrap();
        let start = Instant::now();
        assert_eq!(collect_group(&recv, 256).unwrap().len(), 1);
        assert!(start.elapsed() < Duration::from_millis(50), "{:?}", start.elapsed());
        drop(send);
    }

    #[test]
    fn warming_up_repeats_until_no_batch_size_is_slow() {
        // the first two runs of each size are slow, as when libtorch still compiles the network
        let mut runs = std::collections::HashMap::new();
        warm_up_until_steady(&[1, 8, 64], |size| {
            let run = runs.entry(size).or_insert(0);
            *run += 1;
            Duration::from_millis(if *run <= 2 { 3000 } else { 5 })
        });
        assert!(runs.len() == 3 && runs.values().all(|&n| n >= 4), "{runs:?}");

        // a network that never settles must not keep the bot waiting for ever
        let mut count = 0;
        warm_up_until_steady(&[1], |_| {
            count += 1;
            Duration::from_millis(if count % 2 == 0 { 1 } else { 1000 })
        });
        assert!(count < 50);
    }

    #[test]
    fn a_new_net_is_swapped_in_without_stopping_the_old_one() {
        let path = |name: &str| {
            let root = env!("CARGO_MANIFEST_DIR");
            NetSource::Path(format!("{root}/../../tests/fixtures/{name}"))
        };
        let (net_send, net_recv) = flume::unbounded();
        let (job_send, job_recv) = flume::unbounded();
        let (ready_send, ready_recv) = flume::unbounded();
        thread::spawn(move || executor_main_prewarmed(net_recv, job_recv, 8, None, ready_send, 0));
        // the width of the policy output tells the two networks apart
        let policy_width = || {
            let (packet, answer) = request(1);
            job_send.send(packet).unwrap();
            let ReturnMessage::ReturnMessage(answer) =
                answer.recv_timeout(Duration::from_secs(60)).expect("no answer");
            answer.unwrap().packet.1.len()
        };
        let wait = Duration::from_secs(60);

        net_send.send(path("echo_net.ts")).unwrap();
        assert!(ready_recv.recv_timeout(wait).unwrap());
        let first = policy_width();
        assert_ne!(first, 10);

        // a net that cannot be loaded leaves the old one playing
        net_send.send(path("missing.ts")).unwrap();
        assert!(!ready_recv.recv_timeout(wait).unwrap());
        assert_eq!(policy_width(), first);

        net_send.send(path("half_net.ts")).unwrap();
        while ready_recv.is_empty() {
            policy_width(); // answered all the time
        }
        assert!(ready_recv.recv().unwrap());
        assert_eq!(policy_width(), 10);

        // the executor exits the process once its channels close, so keep them open
        std::mem::forget((net_send, job_send));
    }
}
