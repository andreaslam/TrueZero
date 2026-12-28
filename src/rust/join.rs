//! Lets data generators on other PCs join the training server over the internet.
//!
//! A program on the server's own PC connects as before. A connection from any other address must
//! first send the join key. It is then relayed to the server through a local connection of its own,
//! so a slow or dead internet link never holds up the server.

use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{IpAddr, Shutdown, SocketAddr, TcpStream},
    path::Path,
    thread,
    time::Duration,
};

use crate::message_types::{DataFileType, Entity, MessageServer, MessageType};

pub const SERVER_PORT: u16 = 38475;

/// Where a data generator finds the server.
#[derive(Debug, PartialEq, Clone)]
pub struct ServerAddress {
    pub address: String,
    /// `None` for the server on this PC.
    pub key: Option<String>,
}

impl ServerAddress {
    /// Reads the command line: nothing (the server on this PC), or the server's IP and join key.
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        match args {
            [] => Ok(Self {
                address: format!("127.0.0.1:{SERVER_PORT}"),
                key: None,
            }),
            [ip, key] if is_key(key) => Ok(Self {
                address: if ip.contains(':') {
                    ip.clone()
                } else {
                    format!("{ip}:{SERVER_PORT}")
                },
                key: Some(key.clone()),
            }),
            _ => Err(
                "to join a server on another PC, give its IP address and join key, as in the \
                      command that the server prints when it starts"
                    .to_string(),
            ),
        }
    }
}

const KEY_LENGTH: usize = 32;

fn is_key(key: &str) -> bool {
    key.len() == KEY_LENGTH && key.bytes().all(|c| c.is_ascii_hexdigit())
}

/// The join key kept in `path`, or a new random one saved there.
pub fn load_or_create_key(path: &Path) -> String {
    if let Ok(saved) = fs::read_to_string(path) {
        if is_key(saved.trim()) {
            return saved.trim().to_string();
        }
    }
    let key = format!("{:032x}", rand::random::<u128>());
    if let Err(e) = fs::write(path, &key) {
        eprintln!("[Warning] could not save the join key, so it changes at the next start: {e}");
    }
    key
}

const IP_SERVICE: &str = "checkip.amazonaws.com";

/// This network's public IP address, from a web service that replies with the caller's address.
pub fn public_ip() -> io::Result<IpAddr> {
    let mut stream = TcpStream::connect((IP_SERVICE, 80))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(
        format!("GET / HTTP/1.1\r\nHost: {IP_SERVICE}\r\nConnection: close\r\n\r\n").as_bytes(),
    )?;
    let mut response = String::new();
    stream.take(4096).read_to_string(&mut response)?;
    parse_ip_response(&response)
        .ok_or_else(|| io::Error::other(format!("{IP_SERVICE} did not reply with an IP address")))
}

fn parse_ip_response(response: &str) -> Option<IpAddr> {
    let (_headers, body) = response.split_once("\r\n\r\n")?;
    body.lines().find_map(|line| line.trim().parse().ok())
}

/// What a joined PC may send. Not nets: a net is a program that `main` would run.
fn may_send(purpose: &MessageType) -> bool {
    matches!(
        purpose,
        MessageType::Initialise(Entity::RustDataGen)
            | MessageType::RequestingNet()
            | MessageType::StatisticsSend(_)
    ) || matches!(
        purpose,
        MessageType::JobSendData(files) if matches!(
            files.as_slice(),
            [DataFileType::BinFile(_), DataFileType::OffFile(_), DataFileType::MetaDataFile(_)]
        )
    )
}

/// What a joined PC needs from the server, which also sends every client everyone's games.
fn is_for_generators(line: &[u8]) -> bool {
    line.starts_with(br#"{"purpose":{"NewNetworkData""#)
        || line.starts_with(br#"{"purpose":{"IdentityConfirmation""#)
}

/// A joined PC that takes in nothing for this long is dropped.
const STALLED: Duration = Duration::from_secs(60);

/// Serves one connection from another PC until either side closes it.
pub fn relay_remote(mut remote: TcpStream, key: &str, server: SocketAddr) -> io::Result<()> {
    remote.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut sent = [0; KEY_LENGTH + 1];
    remote.read_exact(&mut sent)?;
    if sent != format!("{key}\n").as_bytes() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "wrong join key",
        ));
    }
    remote.set_read_timeout(None)?;
    remote.set_write_timeout(Some(STALLED))?;

    let server = TcpStream::connect(server)?;
    let close = || {
        let _ = remote.shutdown(Shutdown::Both);
        let _ = server.shutdown(Shutdown::Both);
    };
    // unbounded, so that the server never waits for the internet link
    let (queue, queued) = flume::unbounded::<Vec<u8>>();
    thread::scope(|s| {
        s.spawn(|| {
            let queue = queue; // dropped at the end, which ends the thread below
            let mut reader = BufReader::new(&server);
            let mut line = Vec::new();
            while matches!(reader.read_until(b'\n', &mut line), Ok(n) if n > 0) {
                if is_for_generators(&line) {
                    let _ = queue.send(std::mem::take(&mut line));
                }
                line.clear();
            }
        });
        s.spawn(|| {
            // in small pieces: the time limit is per write, and a net can take minutes to send
            let sent_all = queued.iter().all(|line| {
                line.chunks(64 * 1024)
                    .all(|piece| (&remote).write_all(piece).is_ok())
            });
            if !sent_all {
                eprintln!("[Server] A joined PC stopped taking in data; closing its connection");
            }
            close();
        });

        let mut reader = BufReader::new(&remote);
        let mut line = String::new();
        while matches!(reader.read_line(&mut line), Ok(n) if n > 0) {
            match serde_json::from_str::<MessageServer>(&line) {
                Ok(message) if may_send(&message.purpose) => {
                    // written out again, without any extra fields: the trainer looks for its
                    // commands anywhere in the text of a line
                    let line = serde_json::to_string(&message).expect("serialisation failed");
                    if (&server).write_all((line + "\n").as_bytes()).is_err() {
                        break;
                    }
                }
                _ => eprintln!("[Server] Ignored a message that a joined PC may not send"),
            }
            line.clear();
        }
        close();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message_types::Statistics;
    use std::{net::TcpListener, time::Instant};

    const KEY: &str = "0123456789abcdef0123456789abcdef";

    fn args(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    fn wire(purpose: MessageType) -> String {
        serde_json::to_string(&MessageServer { purpose }).unwrap() + "\n"
    }

    fn games() -> String {
        wire(MessageType::JobSendData(vec![
            DataFileType::BinFile(vec![1, 2, 3]),
            DataFileType::OffFile(vec![4]),
            DataFileType::MetaDataFile(vec![5]),
        ]))
    }

    /// A relay between a fake joining PC and a fake server; returns the PC's end and the listener
    /// that the relay connects to.
    fn start_relay() -> (TcpStream, TcpListener) {
        let public = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let server_addr = server.local_addr().unwrap();
        let pc = TcpStream::connect(public.local_addr().unwrap()).unwrap();
        pc.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (remote, _) = public.accept().unwrap();
        thread::spawn(move || relay_remote(remote, KEY, server_addr));
        (pc, server)
    }

    fn accept_within(listener: &TcpListener, limit: Duration) -> Option<TcpStream> {
        listener.set_nonblocking(true).unwrap();
        let start = Instant::now();
        while start.elapsed() < limit {
            if let Ok((stream, _)) = listener.accept() {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                return Some(stream);
            }
            thread::sleep(Duration::from_millis(5));
        }
        None
    }

    fn joined() -> (TcpStream, TcpStream) {
        let (mut pc, listener) = start_relay();
        pc.write_all(format!("{KEY}\n").as_bytes()).unwrap();
        let server = accept_within(&listener, Duration::from_secs(5)).expect("not let in");
        (pc, server)
    }

    fn next_line(stream: &TcpStream) -> String {
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        line
    }

    #[test]
    fn no_arguments_means_the_server_on_this_pc() {
        let local = ServerAddress::from_args(&[]).unwrap();
        assert_eq!(local.address, "127.0.0.1:38475");
        assert_eq!(local.key, None);
    }

    #[test]
    fn an_ip_and_a_key_join_another_pc() {
        let other = ServerAddress::from_args(&args(&["203.0.113.7", KEY])).unwrap();
        assert_eq!(other.address, "203.0.113.7:38475");
        assert_eq!(other.key.as_deref(), Some(KEY));
        // a router may forward another port
        let other = ServerAddress::from_args(&args(&["203.0.113.7:5000", KEY])).unwrap();
        assert_eq!(other.address, "203.0.113.7:5000");
    }

    #[test]
    fn a_missing_or_malformed_key_is_an_error() {
        assert!(ServerAddress::from_args(&args(&["203.0.113.7", KEY])).is_ok());
        assert!(ServerAddress::from_args(&args(&["203.0.113.7"])).is_err());
        assert!(ServerAddress::from_args(&args(&["203.0.113.7", "short"])).is_err());
        assert!(ServerAddress::from_args(&args(&["203.0.113.7", KEY, "extra"])).is_err());
    }

    #[test]
    fn the_key_is_random_and_survives_a_restart() {
        let folder = std::env::temp_dir().join(format!("tz_join_{}", rand::random::<u64>()));
        std::fs::create_dir(&folder).unwrap();
        let (a, b) = (folder.join("a.txt"), folder.join("b.txt"));
        let key = load_or_create_key(&a);
        assert_eq!(key.len(), 32);
        assert!(key.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(load_or_create_key(&a), key);
        assert_ne!(load_or_create_key(&b), key);
        // a damaged file must not become an empty key that lets everyone in
        std::fs::write(&a, "").unwrap();
        assert_eq!(load_or_create_key(&a).len(), 32);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn reads_the_ip_from_the_reply_and_nothing_else() {
        let ok = "HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n203.0.113.7\n";
        assert_eq!(parse_ip_response(ok), Some("203.0.113.7".parse().unwrap()));
        assert_eq!(
            parse_ip_response("HTTP/1.1 200 OK\r\n\r\n<html>log in</html>"),
            None
        );
        assert_eq!(parse_ip_response(""), None);
    }

    #[test]
    fn a_wrong_key_never_reaches_the_server() {
        let (mut pc, listener) = start_relay();
        let wrong = KEY.replace('0', "f");
        pc.write_all(format!("{wrong}\n{}", games()).as_bytes())
            .unwrap();
        assert!(accept_within(&listener, Duration::from_millis(500)).is_none());
        // closed, not left hanging (a reset is as good as an end of file)
        assert!(matches!(pc.read(&mut [0; 1]), Ok(0) | Err(_)));
        let (_pc, _server) = joined();
    }

    #[test]
    fn a_joined_pc_can_send_games_but_not_nets_or_paths() {
        let (mut pc, server) = joined();
        for refused in [
            MessageType::NewNetworkData(vec![1]),
            MessageType::JobSendPath("x".to_string()),
            MessageType::Initialise(Entity::PythonTraining),
        ] {
            pc.write_all(wire(refused).as_bytes()).unwrap();
        }
        pc.write_all(b"not json\n").unwrap();
        let allowed = [
            wire(MessageType::Initialise(Entity::RustDataGen)),
            wire(MessageType::RequestingNet()),
            wire(MessageType::StatisticsSend(Statistics::EvalsPerSecond(5))),
            games(),
        ];
        pc.write_all(allowed.concat().as_bytes()).unwrap();
        let mut reader = BufReader::new(&server);
        for expected in allowed {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, expected);
        }
    }

    #[test]
    fn a_joined_pc_cannot_hide_trainer_commands_or_send_partial_games() {
        // the trainer looks for its commands anywhere in the text of a line, and expects three files
        let (mut pc, server) = joined();
        let hidden = games().replace("{\"purpose\"", "{\"x\":\"StopServer\",\"purpose\"");
        let partial = wire(MessageType::JobSendData(vec![]));
        pc.write_all((partial + &hidden).as_bytes()).unwrap();
        assert_eq!(next_line(&server), games());
    }

    #[test]
    fn a_joined_pc_gets_its_id_and_nets_but_not_everyones_games() {
        let (pc, mut server) = joined();
        let id = wire(MessageType::IdentityConfirmation((Entity::RustDataGen, 2)));
        let net = wire(MessageType::NewNetworkData(vec![9; 1000]));
        server
            .write_all((games() + &id + &games() + &net).as_bytes())
            .unwrap();
        let mut reader = BufReader::new(&pc);
        for expected in [id, net] {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, expected);
        }
    }

    #[test]
    fn a_pc_that_stops_reading_does_not_hold_up_the_server() {
        let (_pc, mut server) = joined();
        server
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        // far more than the socket buffers hold
        let net = wire(MessageType::NewNetworkData(vec![200; 10_000_000]));
        for _ in 0..3 {
            server
                .write_all(net.as_bytes())
                .expect("the server was held up");
        }
    }

    #[test]
    fn closing_one_side_closes_the_other() {
        let (pc, server) = joined();
        drop(pc);
        assert_eq!(next_line(&server), "");
        let (pc, server) = joined();
        drop(server);
        assert_eq!(next_line(&pc), "");
    }
}
