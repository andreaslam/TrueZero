//! Lichess bot.
//!
//! Gets its networks from the training server (as a `RustDataGen`), evaluates them with the
//! shared batched executors and plays on Lichess: it accepts incoming challenges and
//! challenges other online bots.
//!
//! Recording games for training is off by default. Set `COLLECT_DATA = true` to send
//! finished games to the server like self-play games.

use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use flume::{Receiver, Sender};
use tzrust::{
    data_path, data_path_str,
    executor::{executor_main_prewarmed, Packet},
    fileformat::BinaryOutput,
    mcts_trainer::NetSource,
    message_types::{DataFileType, Entity, MessageServer, MessageType, Statistics},
    selfplay::CollectorMessage,
};

#[path = "lichess/game.rs"]
mod game;
#[path = "lichess/runtime.rs"]
mod runtime;

const GAMES_PER_FILE: usize = 100;
/// Wait between attempts to (re)connect to the training server.
const SERVER_RECONNECT_DELAY: Duration = Duration::from_secs(1);

/// The current connection to the training server, `None` while disconnected.
type ServerLink = Arc<Mutex<Option<TcpStream>>>;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

pub struct Config {
    pub token: String,
    pub server_addr: String,
    pub num_executors: usize,
    pub batch_size: usize,
    pub queue_capacity: usize,
    pub max_concurrent_games: usize,
    /// Record finished games and send them to the server for training.
    pub collect_data: bool,
}

impl Config {
    /// Settings are the constants below; only the API token (a secret) comes from the
    /// environment or `.env`.
    fn new() -> Self {
        Self {
            token: env::var("LICHESS_API_KEY").expect("LICHESS_API_KEY must be set"),
            server_addr: format!("{SERVER_HOST}:{SERVER_PORT}"),
            num_executors: NUM_EXECUTORS,
            batch_size: BATCH_SIZE,
            queue_capacity: BATCH_SIZE * NUM_EXECUTORS,
            max_concurrent_games: MAX_CONCURRENT_GAMES,
            collect_data: COLLECT_DATA,
        }
    }
}

const SERVER_HOST: &str = "127.0.0.1";
const SERVER_PORT: u16 = 38475;
/// One is enough: a game waits for its whole batch, so a second one would only split the batches.
const NUM_EXECUTORS: usize = 1;
const BATCH_SIZE: usize = game::LEAVES_IN_FLIGHT;
/// Games played at once; extra challenges are declined.
const MAX_CONCURRENT_GAMES: usize = 4;
/// Record finished games and send them to the server for training.
const COLLECT_DATA: bool = false;

fn main() {
    dotenv::dotenv().ok();
    let config = Config::new();
    println!(
        "[Lichess] {} executor(s), batch size {}, up to {} concurrent games, \
         training data collection {}",
        config.num_executors,
        config.batch_size,
        config.max_concurrent_games,
        if config.collect_data {
            "ON"
        } else {
            "off (set COLLECT_DATA in lichess.rs to enable)"
        }
    );

    let link: ServerLink = Arc::new(Mutex::new(None));

    let (net_senders, net_receivers): (Vec<_>, Vec<_>) = (0..config.num_executors)
        .map(|_| flume::bounded::<NetSource>(1))
        .unzip();
    let (executor_ready_send, executor_ready_recv) = flume::unbounded::<bool>();
    let (net_loaded_send, net_loaded_recv) = flume::bounded::<()>(1);
    let (tensor_send, tensor_recv) = flume::bounded::<Packet>(config.queue_capacity);
    let (collector_send, collector_recv) =
        flume::bounded::<CollectorMessage>(config.max_concurrent_games);
    let (id_send, id_recv) = flume::bounded::<usize>(1);

    std::thread::scope(|scope| {
        let num_executors = config.num_executors;
        let command_link = Arc::clone(&link);
        let server_addr = config.server_addr.clone();
        scope.spawn(move || {
            commander_main(
                &server_addr,
                command_link,
                net_senders,
                executor_ready_recv,
                num_executors,
                net_loaded_send,
                id_send,
            )
        });

        for (executor_id, net_receiver) in net_receivers.into_iter().enumerate() {
            let tensor_recv = tensor_recv.clone();
            let collector_send = collector_send.clone();
            let executor_ready_send = executor_ready_send.clone();
            let batch_size = config.batch_size;
            std::thread::Builder::new()
                .name(format!("executor-{executor_id}"))
                .spawn_scoped(scope, move || {
                    executor_main_prewarmed(
                        net_receiver,
                        tensor_recv,
                        batch_size,
                        Some(collector_send),
                        executor_ready_send,
                        executor_id,
                    )
                })
                .expect("failed to spawn executor thread");
        }

        let collect_link = Arc::clone(&link);
        scope.spawn(move || collector_main(collector_recv, collect_link, id_recv));

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to create the Tokio runtime");
        let result = runtime.block_on(async {
            println!("[Lichess] Waiting for the server to provide the first network...");
            net_loaded_recv
                .recv_async()
                .await
                .map_err(|_| "the server link stopped before a network was loaded")?;
            println!("[Lichess] Network loaded.");
            let collector = config.collect_data.then_some(collector_send);
            runtime::run(&config, tensor_send, collector).await
        });
        if let Err(error) = result {
            eprintln!("[Lichess] Fatal error: {error}");
        }
        // the executors and the commander block forever, so leave instead of joining them
        std::process::exit(1);
    });
}

fn send_message(stream: &mut impl Write, purpose: MessageType) -> std::io::Result<()> {
    let wire = serde_json::to_string(&MessageServer { purpose }).expect("serialisation failed");
    writeln!(stream, "{wire}")?;
    stream.flush()
}

/// Keeps a connection to the training server and loads every network it sends into all
/// executors.
///
/// Registers as a data generator and requests the current network on every (re)connect, so
/// after a server restart the bot picks up whatever net the server then serves; accepted nets
/// are pushed to it live while connected. If the connection drops, it reconnects every
/// `SERVER_RECONNECT_DELAY`; games keep running on the last loaded net meanwhile.
///
/// Each network is written to a temporary file that is deleted once all executors loaded it and
/// warmed it up. Games keep using the previous network until then.
/// `net_loaded` fires once, after the first network is loaded.
fn commander_main(
    server_addr: &str,
    link: ServerLink,
    net_senders: Vec<Sender<NetSource>>,
    executor_ready: Receiver<bool>,
    num_executors: usize,
    net_loaded: Sender<()>,
    id_send: Sender<usize>,
) {
    let _ = fs::create_dir_all(data_path("nets"));
    let mut announced_wait = false;
    loop {
        let Some(stream) = connect(server_addr) else {
            if !announced_wait {
                println!("[Lichess] Waiting for the training server at {server_addr}...");
                announced_wait = true;
            }
            std::thread::sleep(SERVER_RECONNECT_DELAY);
            continue;
        };
        announced_wait = false;
        println!("[Lichess] Connected to the training server.");
        *link.lock().unwrap() = stream.try_clone().ok();

        serve_connection(
            stream,
            &net_senders,
            &executor_ready,
            num_executors,
            &net_loaded,
            &id_send,
        );

        *link.lock().unwrap() = None;
        eprintln!(
            "[Lichess] Lost the training server; reconnecting (games continue on the current net)."
        );
        std::thread::sleep(SERVER_RECONNECT_DELAY);
    }
}

/// Connects, registers as a data generator and asks for the current network.
fn connect(server_addr: &str) -> Option<TcpStream> {
    let mut stream = TcpStream::connect(server_addr).ok()?;
    send_message(&mut stream, MessageType::Initialise(Entity::RustDataGen)).ok()?;
    send_message(&mut stream, MessageType::RequestingNet()).ok()?;
    Some(stream)
}

/// Handles one server connection until it closes.
fn serve_connection(
    stream: TcpStream,
    net_senders: &[Sender<NetSource>],
    executor_ready: &Receiver<bool>,
    num_executors: usize,
    net_loaded: &Sender<()>,
    id_send: &Sender<usize>,
) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let Ok(message) = serde_json::from_str::<MessageServer>(&line) else {
            continue;
        };
        match message.purpose {
            MessageType::IdentityConfirmation((Entity::RustDataGen, id)) => {
                let _ = id_send.try_send(id);
            }
            MessageType::NewNetworkData(data) => {
                let path = data_path_str(&format!(
                    "nets/lichess_net_{}_{}.pt",
                    std::process::id(),
                    unix_nanos()
                ));
                if let Err(error) = fs::write(&path, &data) {
                    eprintln!("[Lichess] Could not save the received network: {error}");
                    continue;
                }
                for sender in net_senders {
                    sender
                        .send(NetSource::Path(path.clone()))
                        .expect("executor network channel disconnected");
                }
                // ready means warmed up: the first evaluations of a network are too slow for a game
                let mut usable = true;
                for _ in 0..num_executors {
                    usable &= executor_ready
                        .recv()
                        .expect("executor stopped before loading the network");
                }
                let _ = fs::remove_file(&path);
                if !usable {
                    eprintln!("[Lichess] Could not use the received network; waiting for the next.");
                    continue;
                }
                println!("[Lichess] Loaded a new network.");
                let _ = net_loaded.try_send(());
            }
            _ => {}
        }
    }
}

/// Forwards executor statistics to the server and, when data collection is on, writes finished
/// games to files that are sent to the server every `GAMES_PER_FILE` games.
fn collector_main(
    receiver: Receiver<CollectorMessage>,
    link: ServerLink,
    id_recv: Receiver<usize>,
) {
    let mut id = None;
    let mut output: Option<(String, BinaryOutput)> = None;
    let mut evals = 0usize;
    let mut evals_since = Instant::now();

    for message in receiver.iter() {
        match message {
            CollectorMessage::FinishedGame(simulation) => {
                let id = *id.get_or_insert_with(|| id_recv.recv().unwrap_or(0));
                let (path, file) = output.get_or_insert_with(|| {
                    let _ = fs::create_dir_all(data_path("games"));
                    let path = data_path_str(&format!("games/lichess_gen_{id}_{}", unix_nanos()));
                    let file = BinaryOutput::new(&path, "chess").expect("create game file");
                    (path, file)
                });
                if let Err(error) = file.append(&simulation) {
                    eprintln!("[Lichess] Could not write a game: {error}");
                    continue;
                }
                println!(
                    "[Lichess] Recorded game {}/{GAMES_PER_FILE}.",
                    file.game_count()
                );
                if file.game_count() >= GAMES_PER_FILE {
                    let path = path.clone();
                    let (_, mut file) = output.take().expect("output is open");
                    match send_game_file(&link, &path, &mut file) {
                        Ok(()) => println!("[Lichess] Sent {GAMES_PER_FILE} games to the server."),
                        Err(error) => eprintln!("[Lichess] Could not send games: {error}"),
                    }
                    for suffix in [".bin", ".off", ".json", ".json.tmp"] {
                        let _ = fs::remove_file(format!("{path}{suffix}"));
                    }
                }
            }
            CollectorMessage::ExecutorStatistics(batch) => {
                evals += batch;
                let elapsed = evals_since.elapsed();
                if elapsed >= Duration::from_secs(1) {
                    let per_second = (evals as f64 / elapsed.as_secs_f64()) as usize;
                    let statistics =
                        MessageType::StatisticsSend(Statistics::EvalsPerSecond(per_second));
                    // statistics are best-effort: skipped while disconnected
                    if let Some(stream) = link.lock().unwrap().as_mut() {
                        if let Err(error) = send_message(stream, statistics) {
                            eprintln!("[Lichess] Could not send statistics: {error}");
                        }
                    }
                    evals = 0;
                    evals_since = Instant::now();
                }
            }
            _ => {}
        }
    }
}

fn send_game_file(
    link: &ServerLink,
    path: &str,
    file: &mut BinaryOutput,
) -> std::io::Result<()> {
    file.finish()?;
    let data = vec![
        DataFileType::BinFile(fs::read(format!("{path}.bin"))?),
        DataFileType::OffFile(fs::read(format!("{path}.off"))?),
        DataFileType::MetaDataFile(fs::read(format!("{path}.json"))?),
    ];
    match link.lock().unwrap().as_mut() {
        Some(stream) => send_message(stream, MessageType::JobSendData(data)),
        None => Err(std::io::Error::new(
            std::io::ErrorKind::NotConnected,
            "not connected to the training server",
        )),
    }
}

fn unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}
