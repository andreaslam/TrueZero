use crossbeam::thread;
use flume::{Receiver, Sender};
use futures::executor::ThreadPool;
use lru::LruCache;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    num::NonZeroUsize,
    panic,
    path::Path,
    sync::{Arc, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tzrust::{
    cache::CacheEntryKey,
    data_path, data_path_str,
    dataformat::{Position, ZeroEvaluationAbs},
    debug_print,
    executor::{executor_main, Packet, TEMP_NETWORK_PREFIX},
    fileformat::BinaryOutput,
    join::ServerAddress,
    mcts_trainer::VIRTUAL_LEAVES,
    message_types::{DataFileType, Entity, MessageServer, MessageType, Statistics},
    selfplay::{self_play_settings, CollectorMessage, DataGen, NUM_EXECUTORS},
    unfinished::UnfinishedGames,
};

/// Every evaluation allocates a few kilobytes on a game thread and frees them on an executor thread,
/// for days on end. mimalloc is built for that pattern and is much cheaper at it than the system one.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn net_checksum(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn net_file_checksum(file_path: &str) -> io::Result<String> {
    let mut file = File::open(file_path)?;
    let mut checksum = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        checksum.update(&buffer[..bytes_read]);
    }
    Ok(format!("{:x}", checksum.finalize()))
}

/// Games in progress are saved this often, and on Ctrl+C, and carried on at the next start. In
/// hidden/, which the trainer moves aside when a new run starts.
const UNFINISHED_GAMES_FILE: &str = "hidden/unfinished_games.bin";
const SAVE_GAMES_EVERY: Duration = Duration::from_secs(5 * 60);

/// The games in progress, for the panic hook.
static GAMES: OnceLock<Arc<UnfinishedGames>> = OnceLock::new();

/// Saves the games in progress before a panic ends the program, as when the server is stopped
/// first. On another thread and with a time limit, because the panicking thread may hold a lock.
fn save_games_after_panic() {
    let Some(games) = GAMES.get().cloned() else {
        return;
    };
    let (done_send, done_recv) = flume::bounded(1);
    std::thread::spawn(move || {
        let _ = done_send.send(games.save());
    });
    match done_recv.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(count)) => eprintln!("Saved {count} unfinished games; they carry on at the next start."),
        other => eprintln!("[Warning] could not save the unfinished games: {other:?}"),
    }
}

/// Saves the games in progress every `SAVE_GAMES_EVERY`, and on Ctrl+C before ending the program.
fn save_games_main(games: &UnfinishedGames) {
    let save = || match games.save() {
        Ok(count) => Some(count),
        Err(e) => {
            eprintln!("[Warning] could not save the unfinished games: {e}");
            None
        }
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("could not start the thread that saves games");
    runtime.block_on(async {
        // one future for the whole run, so Ctrl+C is not missed while saving
        let mut stop = std::pin::pin!(tokio::signal::ctrl_c());
        loop {
            tokio::select! {
                stopped = &mut stop => {
                    stopped.expect("could not listen for Ctrl+C");
                    if let Some(count) = save() {
                        println!("Saved {count} unfinished games; they carry on at the next start.");
                    }
                    std::process::exit(0);
                }
                _ = tokio::time::sleep(SAVE_GAMES_EVERY) => {
                    save();
                }
            }
        }
    });
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let server = ServerAddress::from_args(&args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });

    tch::set_num_threads(1);
    tch::set_num_interop_threads(1);
    let logical_cpus = num_cpus::get();
    let physical_cpus = num_cpus::get_physical();
    if logical_cpus > physical_cpus {
        println!(
            "We have simultaneous multithreading with about {:.2} \
              logical cores to 1 physical core.",
            (logical_cpus as f64) / (physical_cpus as f64)
        );
    } else if logical_cpus == physical_cpus {
        println!(
            "Either we don't have simultaneous multithreading, or our \
              system doesn't support getting the number of physical CPUs."
        );
    } else {
        println!(
            "We have less logical CPUs than physical CPUs, maybe we only have access to \
              some of the CPUs on our system."
        );
    }
    println!("{physical_cpus}");
    let pool = ThreadPool::builder()
        .pool_size(physical_cpus)
        // .pool_size(physical_cpus)
        .create()
        .unwrap();
    env::set_var("RUST_BACKTRACE", "2");

    panic::set_hook(Box::new(|panic_info| {
        eprintln!("Panic occurred: {}", panic_info);
        save_games_after_panic();
        std::process::exit(1);
    }));

    let mut told = false;
    let mut stream = loop {
        match TcpStream::connect(&server.address) {
            Ok(s) => break s,
            Err(e) => {
                if !told {
                    println!("No answer from {} yet ({e}); trying until it answers", server.address);
                    told = true;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    };
    if let Some(key) = &server.key {
        stream
            .write_all(format!("{key}\n").as_bytes())
            .expect("Failed to send the join key");
    }

    let message = MessageServer {
        purpose: MessageType::Initialise(Entity::RustDataGen),
    };
    let serialised = serde_json::to_string(&message).expect("serialisation failed");
    let serialised = serialised + "\n";
    stream
        .write_all(serialised.as_bytes())
        .expect("Failed to send data");
    println!("Connected to server!");

    let num_executors = NUM_EXECUTORS;
    let batch_size = 2048;
    // Games played at once. Each has up to VIRTUAL_LEAVES positions waiting for the network, enough
    // to keep every executor's batch full with a second one queued. More games would only take
    // more memory and finish later.
    let num_generators = 2048;

    let (game_sender, game_receiver) = flume::bounded::<CollectorMessage>(num_generators);
    thread::scope(|s| {
        let mut vec_communicate_exe_send: Vec<Sender<String>> = Vec::new();
        let mut vec_communicate_exe_recv: Vec<Receiver<String>> = Vec::new();

        for _ in 0..num_executors {
            let (communicate_exe_send, communicate_exe_recv) =
                flume::bounded::<String>(num_generators);
            vec_communicate_exe_send.push(communicate_exe_send);
            vec_communicate_exe_recv.push(communicate_exe_recv);
        }

        let (id_send, id_recv) = flume::bounded::<usize>(1);
        let (executor_ready_send, executor_ready_recv) = flume::unbounded::<bool>();

        let _ = s
            .builder()
            .name("commander".to_string())
            .spawn(|_| {
                commander_main(
                    vec_communicate_exe_send,
                    &mut stream.try_clone().expect("clone failed"),
                    id_send,
                    executor_ready_recv,
                    num_executors,
                )
            })
            .unwrap();

        // selfplay threads
        let (tensor_exe_send, tensor_exe_recv) =
            flume::bounded::<Packet>(num_generators * VIRTUAL_LEAVES); // mcts to executor

        for (exec_id, communicate_exe_recv) in vec_communicate_exe_recv.into_iter().enumerate() {
            let eval_per_sec_sender = game_sender.clone();
            let tensor_exe_recv_clone = tensor_exe_recv.clone();
            let executor_ready = executor_ready_send.clone();
            let _ = s
                .builder()
                .name(format!("executor-{}", exec_id).to_string())
                .spawn(move |_| {
                    executor_main(
                        communicate_exe_recv,
                        tensor_exe_recv_clone,
                        batch_size,
                        Some(eval_per_sec_sender),
                        Some(executor_ready),
                        exec_id,
                    )
                })
                .unwrap();
        }

        let (games, saved) =
            UnfinishedGames::open(&data_path(UNFINISHED_GAMES_FILE), num_generators);
        let resumed = saved.iter().filter(|positions| !positions.is_empty()).count();
        println!("Carrying on {resumed} unfinished games, {} new", num_generators - resumed);
        let games = Arc::new(games);
        let _ = GAMES.set(games.clone());
        let games_to_save = games.clone();
        let _ = s
            .builder()
            .name("save-games".to_string())
            .spawn(move |_| save_games_main(&games_to_save))
            .unwrap();

        for (n, positions) in saved.into_iter().enumerate() {
            let games = games.clone();
            let sender_clone = game_sender.clone();
            let selfplay_master = DataGen { iterations: 1 };
            let tensor_exe_send_clone = tensor_exe_send.clone();
            let fut_generator = async move {
                generator_main(
                    sender_clone,
                    selfplay_master,
                    tensor_exe_send_clone,
                    n,
                    games,
                    positions,
                )
                .await;
            };
            pool.spawn_ok(fut_generator);
        }

        let _ = s
            .builder()
            .name("collector".to_string())
            .spawn(|_| {
                collector_main(
                    &game_receiver,
                    &mut stream.try_clone().expect("clone failed"),
                    id_recv,
                )
            })
            .unwrap();
    })
    .unwrap();
}

async fn generator_main(
    sender_collector: Sender<CollectorMessage>,
    datagen: DataGen,
    tensor_exe_send: Sender<Packet>,
    id: usize,
    games: Arc<UnfinishedGames>,
    mut positions: Vec<Position>,
) {
    let settings = self_play_settings();

    let nps_sender = sender_collector.clone();

    // implement caching

    let mut cache: LruCache<CacheEntryKey, ZeroEvaluationAbs> =
        LruCache::new(NonZeroUsize::new(settings.max_nodes.unwrap() as usize).unwrap());

    loop {
        let sim = datagen
            .resume_game(
                &tensor_exe_send,
                &nps_sender,
                &settings,
                id,
                &mut cache,
                None,
                None,
                std::mem::take(&mut positions),
                |position| games.record(id, position),
            )
            .await;
        sender_collector
            .send_async(CollectorMessage::FinishedGame(sim))
            .await
            .unwrap();
        games.clear(id);
    }
}

/// Runs a file operation again for up to a minute if it fails: the data folder may be on a network
/// drive, where a short outage must not end a run nobody is watching.
fn retry_io<T>(action: &str, mut operation: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 0..60 {
        match operation() {
            Err(e) => {
                eprintln!("[Warning] I/O error {action}: {e}; trying again");
                std::thread::sleep(Duration::from_secs(1));
            }
            done => return done,
        }
    }
    operation()
}

fn new_game_file(id: usize) -> (String, BinaryOutput) {
    let file_save_time_num = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("Time went backwards")
        .as_nanos();
    let path = data_path_str(&format!("games/gen_{}_games_{}", id, file_save_time_num));
    let bin_output = retry_io("creating a game file", || {
        BinaryOutput::new(path.clone(), "chess")
    })
    .unwrap_or_else(|e| panic!("could not create game file {path}: {e}"));
    (path, bin_output)
}

/// An I/O error while writing a batch of games (seen intermittently on Windows, e.g. a
/// sharing violation from antivirus or a network drive) loses that batch, not the generator.
fn discard_game_file(path: &str, action: &str, e: &io::Error, games: usize) {
    eprintln!(
        "[collector][Warning] I/O error {action} {path}: {e} (kind {:?}, os error {:?}); \
         discarding this batch of {games} games and starting a new file",
        e.kind(),
        e.raw_os_error()
    );
    for ext in [".bin", ".off", ".json", ".json.tmp"] {
        let _ = fs::remove_file(format!("{path}{ext}"));
    }
}

fn serialise_file_to_bytes(file_path: &str) -> io::Result<Vec<u8>> {
    let mut file = File::open(file_path)?;
    let metadata = file.metadata()?;
    let file_size = metadata.len() as usize;
    let mut buffer = Vec::with_capacity(file_size);
    file.read_to_end(&mut buffer)?;
    Ok(buffer)
}

fn collector_main(
    receiver: &Receiver<CollectorMessage>,
    server_handle: &mut TcpStream,
    id_recv: Receiver<usize>,
) {
    let _thread_name = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_owned();
    debug_print!("Initialised {}", _thread_name);
    let folder_name = data_path("games");
    if let Err(e) = fs::create_dir(&folder_name) {
        if e.kind() != std::io::ErrorKind::AlreadyExists {
            println!("Error creating folder: {}", e);
        }
    } else {
        println!("created {}", folder_name.display());
    }
    let id = id_recv.recv().unwrap();
    let (mut path, mut bin_output) = new_game_file(id);
    let mut nps_start_time = Instant::now();
    let mut nps_vec: Vec<usize> = Vec::new();
    let mut evals_start_time = Instant::now();
    let mut evals_vec: Vec<usize> = Vec::new();
    let files = [".bin", ".off", ".json"];
    loop {
        let msg = receiver.recv().unwrap();
        match msg {
            CollectorMessage::FinishedGame(sim) => {
                if let Err(e) = bin_output.append(&sim) {
                    let (old_path, games) = (path.clone(), bin_output.game_count());
                    // replacing the output closes the old file handles before deleting the files
                    (path, bin_output) = new_game_file(id);
                    discard_game_file(&old_path, "appending a game to", &e, games);
                    continue;
                }
                if bin_output.game_count() >= 100 && bin_output.position_count() >= 25000 {
                    if let Err(e) = bin_output.finish() {
                        let (old_path, games) = (path.clone(), bin_output.game_count());
                        // replacing the output closes the old file handles before deleting the files
                        (path, bin_output) = new_game_file(id);
                        discard_game_file(&old_path, "finishing", &e, games);
                        continue;
                    }
                    let read = retry_io("reading a finished game file", || {
                        files
                            .iter()
                            .map(|file| serialise_file_to_bytes(&format!("{path}{file}")))
                            .collect::<io::Result<Vec<_>>>()
                    });
                    let file_data = match read {
                        Ok(file_data) => file_data,
                        Err(e) => {
                            let (old_path, games) = (path.clone(), bin_output.game_count());
                            (path, bin_output) = new_game_file(id);
                            discard_game_file(&old_path, "reading", &e, games);
                            continue;
                        }
                    };

                    let (bin_file, off_file, metadata) = (
                        file_data[0].clone(),
                        file_data[1].clone(),
                        file_data[2].clone(),
                    );

                    let message = MessageServer {
                        purpose: MessageType::JobSendData(vec![
                            DataFileType::BinFile(bin_file),
                            DataFileType::OffFile(off_file),
                            DataFileType::MetaDataFile(metadata),
                        ]),
                    };
                    let mut serialised =
                        serde_json::to_string(&message).expect("serialisation failed");
                    serialised += "\n";
                    server_handle.write_all(serialised.as_bytes()).unwrap();
                    for file in files {
                        let file_path = format!("{}{}", path, file);
                        if let Err(e) = fs::remove_file(&file_path) {
                            eprintln!("[Warning] could not delete sent file {file_path}: {e}");
                        }
                    }

                    (path, bin_output) = new_game_file(id);
                }
            }
            CollectorMessage::GeneratorStatistics(nps) => {
                if nps_start_time.elapsed() >= Duration::from_secs(1) {
                    let nps: usize = nps_vec.iter().sum();
                    nps_start_time = Instant::now();
                    nps_vec = Vec::new();
                    let message = MessageServer {
                        purpose: MessageType::StatisticsSend(Statistics::NodesPerSecond(nps)),
                    };
                    let mut serialised =
                        serde_json::to_string(&message).expect("serialisation failed");
                    serialised += "\n";
                    server_handle.write_all(serialised.as_bytes()).unwrap();
                } else {
                    nps_vec.push(nps);
                }
            }
            CollectorMessage::ExecutorStatistics(evals_per_sec) => {
                if evals_start_time.elapsed() >= Duration::from_secs(1) {
                    let evals_per_second: usize = evals_vec.iter().sum();
                    evals_start_time = Instant::now();
                    evals_vec = Vec::new();
                    let message = MessageServer {
                        purpose: MessageType::StatisticsSend(Statistics::EvalsPerSecond(
                            evals_per_second,
                        )),
                    };
                    let mut serialised =
                        serde_json::to_string(&message).expect("serialisation failed");
                    serialised += "\n";
                    server_handle.write_all(serialised.as_bytes()).unwrap();
                } else {
                    evals_vec.push(evals_per_sec);
                }
            }
            CollectorMessage::GameResult(_) => {}
            CollectorMessage::TestingResult(_) => {}
            CollectorMessage::TestingControl(_) => {}
        }
    }
}

fn commander_main(
    vec_exe_sender: Vec<Sender<String>>,
    server_handle: &mut TcpStream,
    id_sender: Sender<usize>,
    executor_ready_receiver: Receiver<bool>,
    num_executors: usize,
) {
    let mut curr_net = String::new();
    let mut is_initialised = false;
    let mut net_path = String::new(); // initialize net_path with an empty string
    let mut cloned_handle = server_handle.try_clone().unwrap();
    let mut reader = BufReader::new(server_handle);
    let mut net_path_counter = 0;
    let mut generator_id: usize = 0;
    let mut net_timestamp = SystemTime::now();
    let net_save_time_duration = net_timestamp
        .duration_since(UNIX_EPOCH)
        .expect("Time went backwards");
    let mut net_save_timestamp = net_save_time_duration.as_nanos();
    let mut curr_net_checksum: Option<String> = None;
    loop {
        let mut recv_msg = String::new();
        if !matches!(reader.read_line(&mut recv_msg), Ok(n) if n > 0) {
            if !is_initialised {
                panic!("the server closed the connection; if it is on another PC, check the join key");
            }
            panic!("the server closed the connection");
        }
        let message = match serde_json::from_str::<MessageServer>(&recv_msg) {
            Ok(message) => message,
            Err(_) => {
                recv_msg.clear();
                continue;
            }
        };

        if is_initialised {
            match message.purpose {
                MessageType::Initialise(_) => {}
                MessageType::JobSendPath(_) => {}
                MessageType::StatisticsSend(_) => {}
                MessageType::RequestingNet() => {}
                MessageType::NewNetworkPath(_) => {}
                MessageType::IdentityConfirmation(_) => {}
                MessageType::JobSendData(_) => {}
                MessageType::NewNetworkData(data) => {
                    let checksum = net_checksum(&data);
                    let loaded_checksum = curr_net_checksum.clone().or_else(|| {
                        if curr_net.is_empty() {
                            None
                        } else {
                            net_file_checksum(&curr_net).ok()
                        }
                    });
                    if loaded_checksum.as_deref() == Some(checksum.as_str()) {
                        println!("[Datagen] Ignoring duplicate network {}", checksum);
                        curr_net_checksum = loaded_checksum;
                        recv_msg.clear();
                        continue;
                    }
                    println!("[Datagen] new net data {}", checksum);
                    // in the system's temporary folder, not the data folder, which may be on a
                    // network drive: the executors load this file straight away and it is deleted
                    net_path = env::temp_dir()
                        .join(format!(
                            "{}{}_{}_{}.pt",
                            TEMP_NETWORK_PREFIX, generator_id, net_path_counter, net_save_timestamp
                        ))
                        .to_string_lossy()
                        .into_owned();
                    fs::write(&net_path, &data)
                        .unwrap_or_else(|e| panic!("could not write {net_path}: {e}"));
                    net_timestamp = SystemTime::now();
                    let net_save_time_duration = net_timestamp
                        .duration_since(UNIX_EPOCH)
                        .expect("Time went backwards");
                    net_save_timestamp = net_save_time_duration.as_nanos();
                    net_path_counter += 1;
                    curr_net_checksum = Some(checksum);
                }
                MessageType::TBLink(_) => {}
                MessageType::CreateTB() => {}
                MessageType::TBLinkRequest() => {}
                MessageType::EvaluationRequest(_) => {}
                MessageType::TestResult(_) => {}
            }
        } else {
            match message.purpose {
                MessageType::Initialise(_) => {}
                MessageType::JobSendPath(_) => {}
                MessageType::StatisticsSend(_) => {}
                MessageType::RequestingNet() => {}
                MessageType::NewNetworkPath(_) => {}
                MessageType::IdentityConfirmation((entity, id)) => match entity {
                    Entity::RustDataGen => {
                        generator_id = id;
                        id_sender.send(id).unwrap();
                        is_initialised = true;
                    }
                    _ => {
                        println!("[Warning] Wrong entity, got {:?}", entity)
                    }
                },
                MessageType::JobSendData(_) => {}
                MessageType::NewNetworkData(_) => {}
                MessageType::TBLink(_) => {}
                MessageType::CreateTB() => {}
                MessageType::TBLinkRequest() => {}
                MessageType::EvaluationRequest(_) => {}
                MessageType::TestResult(_) => {}
            }
        }

        if curr_net != net_path && !net_path.is_empty() {
            println!("updating net to: {}", net_path.clone());
            let exists_file = Path::new(&curr_net).is_file();
            if exists_file {
                match fs::remove_file(curr_net.clone()) {
                    Ok(_) => {
                        println!("Deleted net {}", curr_net);
                    }
                    Err(e) => eprintln!("Error deleting the file: {}", e),
                }
            }
            for exe_sender in &vec_exe_sender {
                exe_sender.send(net_path.clone()).unwrap();
                debug_print!("sent net!");
            }
            for _ in 0..num_executors {
                executor_ready_receiver
                    .recv()
                    .expect("executor disconnected before loading network");
            }
            if Path::new(&net_path)
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(TEMP_NETWORK_PREFIX))
            {
                if let Err(e) = fs::remove_file(&net_path) {
                    eprintln!("[Warning] could not delete {net_path}: {e}");
                }
            }

            curr_net = net_path.clone();
        }
        if net_path.is_empty() {
            // actively request for net path

            let message = MessageServer {
                purpose: MessageType::RequestingNet(),
            };
            let mut serialised = serde_json::to_string(&message).expect("serialisation failed");
            serialised += "\n";
            cloned_handle.write_all(serialised.as_bytes()).unwrap();
        }
        recv_msg.clear();
    }
}
