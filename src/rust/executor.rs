use crate::{
    debug_print,
    decoder::eval_state,
    mcts_trainer::{Net, NetSource}, selfplay::CollectorMessage,
    utils::TimeStampDebugger,
};

use crossbeam::thread;

use flume::{Receiver, RecvError, RecvTimeoutError, Selector, Sender};

use std::{
    cmp::min,
    collections::VecDeque,
    process,
    time::{Duration, Instant},
};
use tch::Tensor;

const PARTIAL_BATCH_TIMEOUT: Duration = Duration::from_micros(1);
pub const TEMP_NETWORK_PREFIX: &str = "tz_temp_net_";

pub struct Packet {
    pub job: Tensor,
    pub resender: Sender<ReturnMessage>,
    pub id: String,
}

pub struct ExecutorPacket {
    pub job: VecDeque<Tensor>,
    pub resenders: VecDeque<Sender<ReturnMessage>>,
    pub id: VecDeque<String>,
}

pub struct ReturnPacket {
    pub packet: (Tensor, Tensor),
    pub id: String,
}

pub enum Message {
    NewNetwork(Result<String, RecvError>),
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

/// Takes the next batch of requests from `receiver` without any timed wait.
///
/// Blocks until at least one request is queued, then also takes every request already
/// queued, up to `max_batch_size`, and returns at once. It never waits for requests that
/// have not arrived yet: a timed wait for stragglers costs at least one OS timer tick on
/// Windows (`recv_timeout` rounds up to whole milliseconds and the default tick is
/// ~15.6 ms), which capped single-game search (UCI, Lichess) at ~64 evaluations per second.
/// Under load batches still grow, because requests queue up while the executor is busy.
///
/// Returns `None` once every sender is dropped and nothing is left in the queue.
pub fn collect_batch<T>(receiver: &Receiver<T>, max_batch_size: usize) -> Option<Vec<T>> {
    let _ = (receiver, max_batch_size);
    Some(Vec::new()) // stub
}

fn handle_requests(
    handler_send: Sender<ExecutorPacket>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
) {
    let mut input_vec: VecDeque<Tensor> = VecDeque::new();
    let mut output_senders: VecDeque<Sender<ReturnMessage>> = VecDeque::new();
    let mut id_vec: VecDeque<String> = VecDeque::new();
    // maximum time a partial batch may wait before being flushed to the GPU. Self-play
    // datagen fills its large batch well within this window, so this only triggers for
    // finite/low-concurrency workloads (e.g. the GateTester match tail), preventing the
    // partial-batch deadlock where the executor waits forever for a batch that never fills.
    let flush_batch = |input_vec: &mut VecDeque<Tensor>,
                       output_senders: &mut VecDeque<Sender<ReturnMessage>>,
                       id_vec: &mut VecDeque<String>| {
        if input_vec.is_empty() {
            return true;
        }
        let pack = ExecutorPacket {
            job: std::mem::take(input_vec),
            resenders: std::mem::take(output_senders),
            id: std::mem::take(id_vec),
        };
        handler_send.send(pack).is_ok()
    };

    loop {
        match tensor_receiver.recv_timeout(PARTIAL_BATCH_TIMEOUT) {
            Ok(job) => {
                input_vec.push_back(job.job);
                output_senders.push_back(job.resender);
                id_vec.push_back(job.id);
                debug_print!("Executor: received new request!");
                if input_vec.len() >= max_batch_size
                    && !flush_batch(&mut input_vec, &mut output_senders, &mut id_vec)
                {
                    break;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if !flush_batch(&mut input_vec, &mut output_senders, &mut id_vec) {
                    break;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = flush_batch(&mut input_vec, &mut output_senders, &mut id_vec);
                break;
            }
        }
    }
}

pub fn executor_main(
    net_receiver: Receiver<String>,
    tensor_receiver: Receiver<Packet>,
    max_batch_size: usize,
    evals_per_sec_sender: Option<Sender<CollectorMessage>>,
    executor_ready_sender: Option<Sender<bool>>,
    executor_id: usize,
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

    thread::scope(|s| {
        let _ = s
            .builder()
            .name(format!("executor-wait-{}", executor_id).to_string())
            .spawn(move |_| {
                handle_requests(handler_send, tensor_receiver, max_batch_size);
            })
            .unwrap();

        loop {
            let mut selector = Selector::new();
            // begin_event_with_color("waiting_for_job", CL_ORANGE);
            let _sw = Instant::now();
            assert!(network.is_some() || !graph_disconnected);

            if !graph_disconnected {
                selector = selector.recv(&net_receiver, Message::NewNetwork);
                waiting_for_batch_debugger.record("waiting_for_batch", &thread_name);
            }

            if let Some(_) = network {
                selector = selector.recv(&handler_recv, Message::JobTensorExecutor);
            }

            let message = selector.wait();

            match message {
                Message::StopServer => break,
                Message::NewNetwork(Ok(graph)) => {
                    handle_new_graph(&mut network, Some(graph.into()), &thread_name, executor_id);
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
                    let i_v = input_vec.make_contiguous();
                    let input_tensors = Tensor::cat(i_v, 0);

                    evaluation_time_taken_debugger.reset();
                    let (board_eval, policy) =
                        eval_state(input_tensors, network).expect("Evaluation failed");
                    evaluation_time_taken_debugger.record("evaluation_time_taken", &thread_name);
                    evaluation_time_taken_debugger.reset();
                    match evals_per_sec_sender {
                        Some(ref sender) => {
                            sender
                                .send(CollectorMessage::ExecutorStatistics(batch_size))
                                .unwrap();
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
                        let result = (board_eval.get(i as i64), policy.get(i as i64));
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

                    drop(input_vec.drain(0..batch_size));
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
                handle_requests(handler_send, tensor_receiver, max_batch_size);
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
                Message::JobTensor(_) => {}
                Message::JobTensorExecutor(job) => {
                    let job = job.expect("JobTensor should be available");
                    let network = network.as_mut().expect("Network should be available");
                    let mut input_vec = job.job;
                    let mut id_vec = job.id;
                    let mut output_senders = job.resenders;

                    let batch_size = min(max_batch_size, input_vec.len());
                    let i_v = input_vec.make_contiguous();
                    let input_tensors = Tensor::cat(&i_v[..batch_size], 0);
                    let (board_eval, policy) =
                        eval_state(input_tensors, network).expect("Evaluation failed");
                    for i in 0..batch_size {
                        let sender = output_senders
                            .pop_front()
                            .expect("There should be a sender for each job");
                        let id = id_vec
                            .pop_front()
                            .expect("There should be an ID for each job");
                        let result = (board_eval.get(i as i64), policy.get(i as i64));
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
    use super::collect_batch;
    use std::{
        thread,
        time::{Duration, Instant},
    };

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
}
