
<div align="center">

<img src="https://github.com/andreaslam/TrueZero/blob/main/TrueZero.png" alt="TrueZero logo">

### A Python and Rust chess engine that starts from Zero.
<img src="https://img.shields.io/badge/Powered%20by-Rust-b7410e" alt="Powered by Rust">
<img src="https://img.shields.io/badge/Powered%20by-Python-306998" alt="Powered by Python">
<img src="https://badgen.net/github/commits/andreaslam/TrueZero/main" alt="Total commits">
</div>

## About the Engine 
Instead of using hand-crafted evaluations (HCE), this AI learns how to play through playing against itself, starting with zero prior knowledge except for the rules of chess.

The chess engine will then play games against itself using the evaluation to evaluate chess positions, done using [Monte Carlo Tree Search (MCTS)](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search).

This project is still very much work-in-progress.

## Engine setup

Firstly, download this repository onto your computer. 

```
git clone https://github.com/andreaslam/TrueZero
```

Make sure you have Rust installed. If not, follow the instructions [here](https://doc.rust-lang.org/book/ch01-01-installation.html). 
Make sure you have Python installed. If not, download the latest version [here]([https://doc.rust-lang.org/book/ch01-01-installation.html](https://www.python.org/downloads/)). 
Configure `tch-rs` from the instructions [here](https://github.com/LaurentMazare/tch-rs/blob/main/README.md). For now, the neural net for this project is not provided but the NN architecture is available [here](https://github.com/andreaslam/TrueZero/blob/main/network.py) for reference.

Navigate to the Rust crate (which lives in `src/rust`):

```
cd TrueZero/src/rust
```

Then, build using `cargo`:

```
cargo build --release
```

Then choose a binary to run!

## Docker deployment

TrueZero has a reproducible CUDA/LibTorch container workflow for local,
NVIDIA GPU, and HPC deployments. It builds and tests automatically on pushes
to `main`, publishing successful images to GHCR. See
[`DOCKER.md`](DOCKER.md) for prerequisites, persistent model storage, GPU
execution, one-command updates, rollback, and Slurm/Apptainer usage.

> **Project layout:** Rust binaries live in `src/rust/src/bin/` and are auto-discovered by Cargo. Data folders (`nets/`, `games/`, `hidden/`, `python_client_games/`, `experiment_nets/`, `frames/`) live at the **project root** (`TrueZero/`) and are resolved automatically — both the Rust code (`tzrust::data_path()`) and the Python code (`src/python/paths.py`) anchor paths to the project root, so you can run everything from any working directory.

## Setting environment variables


## Python environment

Python dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). From the project root:

```
uv sync
```

This creates `.venv/` with Python 3.12 (from `.python-version`) and every default dependency group: `torch`, `gui` (training plots, GUI), `viz` (visualisation, TensorBoard) and `tools`. Run scripts with `uv run`, e.g. `uv run python client.py`, or activate `.venv` first. To install only the libtorch version the Rust `tch` crate is built against (what the Docker image uses), run `uv sync --no-default-groups --group tch`.

On Windows, `uv sync` installs the CUDA builds of torch from PyTorch's own index, because the ones on PyPI are CPU-only. `client.py` prints `Using: cuda` when training is on the GPU.

## Setting environment variables

Set the following environment variables to configure `tch-rs` before running anything (or `source script.sh`).

```
export LIBTORCH_USE_PYTORCH=1
PYTORCH_PATH=$(uv run python -c "import torch; print(torch.__path__[0])")
export LD_LIBRARY_PATH="$PYTORCH_PATH/lib:$LD_LIBRARY_PATH"
```

On Windows, it's
```
$env:LIBTORCH_USE_PYTORCH=1
$PYTORCH_PATH = uv run python -c "import torch; print(torch.__path__[0])"
$env:PATH = "$PYTORCH_PATH\lib;$env:PATH"
```

## Running Data Generation and Training

Before data generation, ensure that the loaded copy of the Repository is up-to-date.

```
git pull
```

To run data generation, simply run the python training client `client.py`, the `main` binary and the `server` binary as follows. Open a new terminal window for each.

Python side (from `src/python`):

```
cd src/python
uv run python client.py
```

Rust side (from `src/rust`):

```
cd src/rust
cargo run --bin main --release
```

```
cd src/rust
cargo run --bin server --release
```

These three are enough: every new network goes straight to self-play. To make a new network beat the current one first, set `GATING` to `true` in `message_types.rs`, rebuild, and also run `cargo run --bin trainenginetest --release`.

### Self-play on more PCs

When `server` starts, it prints this network's public IP address and a command. Run that command on another PC, in `src/rust` of a clone at the same commit, and its games join the run:

```
cargo run --bin main --release -- <IP> <join key>
```

- TCP port 38475 must be open to the server's PC, in the router and in the firewall. `server` cannot open it.
- The join key is in `join_key.txt` in the project root. Keep it private. Delete the file and restart `server` for a new one.
- A joined PC can send games and statistics only. The connection is not encrypted; on a network you do not trust, use a VPN such as Tailscale and give the server's VPN address in place of the public IP.

To start a new run, close every TrueZero program and change `RUN_NAME` in `client.py`. The next start of `client.py` moves the old `nets/`, `hidden/` and `log.npz` to `runs/before_<RUN_NAME>/`; later starts continue the run.

### Lichess bot

`lichess` plays on Lichess with the networks supplied by the training server.
It connects to the server like `main` (a RustDataGen) and evaluates positions with the same
batched executors. Start `server` (and `client.py`, which provides the
networks) as above, export `LICHESS_API_KEY`, then run:

```
cd src/rust
cargo run --bin lichess --release
```

The bot waits until the first network is loaded and warmed up (the first evaluations of
a network are slow), then accepts incoming
standard-chess challenges, offers a rematch after each game (to a bot only while
our games against it raise our rating), and challenges
randomly chosen online bots whenever it has no game in progress. Later
networks are loaded and warmed up in the background as the server sends them; games use
the previous network until then.

Each move is searched for a share of the clock. All games together keep up to
`LEAVES_IN_FLIGHT` (2048, in `lichess/game.rs`) positions in evaluation.

**Training on Lichess games is off by default.** The bot then only plays: it
searches without exploration noise and sends no games to the server. To use
its games as training data, set `COLLECT_DATA = true` in
`src/rust/src/bin/lichess.rs`.

With collection on, the positions where TrueZero was to move are written with
the game's Lichess result (including resignations, timeouts and agreed draws)
and sent to the server every 100 games, like self-play data. Aborted games are
not recorded.

Other settings (`NUM_EXECUTORS`, `BATCH_SIZE`, `MAX_CONCURRENT_GAMES`, server
address) are constants at the top of `lichess.rs`.

All data (`nets/`, `games/`, `hidden/`, `python_client_games/`, `log.npz`) is read from and written to the project root automatically, regardless of where you launch each process.

## Running the Engine in UCI

To use TrueZero through UCI, run the following from `src/rust`:

```
cd src/rust
cargo run --bin ucimain --release -- nets/tz_42.pt
```

The optional argument is the network file: a path that exists as given (absolute or relative to the current directory) is used directly, otherwise it is resolved relative to the project root. Without it, the engine uses the network compiled into the binary, chosen at build time with `TZ_DEFAULT_NET` (default `tz_36.pt` at the project root; if that file is missing, the build warns and `ucimain` then requires the argument). The compiled binaries (in `src/rust/target/release/`) find libtorch through their rpath, so they can be launched directly from any directory without setting library paths.

### Self-contained executables

To get a single file that runs on a machine with no libtorch, Python or network files (same OS and CPU architecture):

```
src/rust/bundle.sh            # ucimain; or list binaries: src/rust/bundle.sh ucimain getmove
```

This writes `dist/ucimain`. It embeds the binary, its default network and the libtorch libraries (compressed, ~31 MB on macOS CPU/MPS; a CUDA libtorch on Linux is much larger). On first run it unpacks them into a per-version cache directory (`~/Library/Caches/truezero`, `~/.cache/truezero`, or `$TZ_BUNDLE_CACHE`), which takes a couple of seconds; later runs start immediately.

## Internal Engine testing (non-UCI compliant)
- `getdecode.rs` - used for obtaining the encoded NN inputs.
- `getmove.rs` - used for obtaining a single tree search.
- `getgame.rs` - used for obtaining a game.
- `enginetest.rs` - plays two nets against each other and reports the Elo difference.
- `folderenginetest.rs` - plays all nets in a folder against each other and ranks them by Elo: `cargo run --release --bin folderenginetest -- <folder>`. It can be stopped and restarted at any time.
- `getinferencetime.rs` - used for benchmarking inference times and batching effectiveness through calculating the nodes/s.

## External Engine testing (UCI compliant)
- `uci.rs` - contains code for UCI implementation. Code modified from JW's [monty](https://github.com/official-monty/monty) engine
- `ucimain.rs` - used for running games using UCI.

## Source code for the Engine
- `boardmanager.rs` - a wrapper for the cozy-chess library. Manages and handles draw conditions, such as fifty-move repetition, threefold repetition and must-draw scenarios.
- `cache.rs` - contains abstractions for the cache key.
- `dataformat.rs` - contains necessary abstractions for `fileformat.rs`.
- `decoder.rs` - used to decode and encode inputs for the Engine. Also handles the creation of child nodes. This is where NN inference happens.
- `dirichlet.rs` - Dirichlet noise generator.
- `elo.rs` - contains code for elo calculation used in `enginetest.rs`.
- `fileformat.rs` - contains the code for saving data files for training the Engine.
- `mcts_trainer.rs` - used for MCTS tree search. Initialises the NN and manages the entire tree search. Adds Dirichlet noise to search results.
- `mcts.rs` - abstraction for non-trainer MCTS search. Supports UCI search options, such as `go infinite`.
- `mvs.rs` - a large array that contains all possible moves in chess. Used for indexing and storing (legal) move order. Statically loads and stored during programme execution.
- `message_types.rs` - contains the message protocols for processes (such as the Generator and the training loop) to communicate with the server and vice vera.
- `selfplay.rs` - facilitates selfplay. This is where search is initialised. Contains temperature management.


### Data Generation and Training components

#### Rust binaries
- `main.rs` - runs multi-threaded data generation code, where each thread runs an independent game. It needs to be connected to `server.rs` via TCP in order to get the latest Neural Net. It also sends key statistics for live telemetry.
- `server.rs` - a TCP server that co-ordinates Rust data generation and Python training. It sends each connected instance a unique identifier, broadcasts key information to different processes, which include statistics, Neural Network information and training settings.

#### Python code

- `client.py` - runs training and manages neural network training. Connects to `server.rs` via TCP to receive file paths for neural network training.

### Utility and visualisation code

- `exec_plotter.py` - debugging code that shows the thread schedule. Useful for debugging async tasks (such as data generation code for the Engine)
- `experiment.py` - code that can convert data generated from `client.py` into TensorBoard-readable format. This is an alternative experiment visualiser. Additionally, the code supports remote visualisation if SSH port forwarding is enabled on your device.
- `gui.py` - GUI code for `scheduler.py`. Code is currently work in progress. Running this file directly launches a demo version without server backend.
- `onnx_exporter.py` - contains code to convert `.pt` model weights to `.onnx`
- `scheduler.py` - code for TrueScheduler, an experiment scheduler for scheduling experiments and monitoring server controls. This GUI also supports remote SSH logins to schedule experiments on external devices. 
- `visualiser.py` - visualises training data and monitoring key performance indicators logged in `client.py`, where code from `lib/plotter.py`. For more details on the `lib` folder see [here](https://github.com/andreaslam/TrueZero?tab=readme-ov-file#credits-and-acknowledgements).
- `visualisenet.py` - code that allows visualisation of neural network activations. Generates a `.gif` file for an animation of a policy-only game. `--mode inspect --fen "<FEN>" [--net nets/tz_N.pt]` writes a PNG per view of one checkpoint's internals for one position (input planes, per-block activation maps, policy-head planes over the board, value/WDL/moves-left, saliency and piece-removal values, filter weights); the views live in `netviews.py`.

## Libraries/technologies used 
This Python and Rust Engine uses the following:
### Python 

- **Matplotlib** - used for plotting and creating animations and visualisations in `visualisenet.py`. 
- **NumPy** - used for processing data (chess board representation after one-hot encoding, handling final outcome and final game result)
- **PyTorch** - used for creating and training the Neural Network. Also used for visualising experiments through its TensorBoard API.

### Rust

- **cozy-chess** - chess move generation library. There is a [simple wrapper](https://github.com/andreaslam/TrueZero/blob/main/src/boardmanager.rs) of this library that TrueZero uses that covers draws, repetitions and serves as an interface between cozy-chess and the rest of the code.
- **flume** - multi-sender, multi-producer channels used to send data between channels for data generation.
- **tch-rs** - Rust wrapper of libtorch. Used for Neural Network inference.
- **crossbeam** - enables multithreading data generation.
- **serde** - serialises messages to send across TCP server and serialises finished data files to binary.


## Credits and Acknowledgements

I would like to extend my heartfelt thanks to **[Karel Peeters](https://github.com/KarelPeeters)** for his persistent help and guidance. Without him this project would not been possible. 

Portions/entire files of code from [KZero](https://github.com/KarelPeeters/kZero) are being used in this Repository with express permission from Karel, which include:

- `src/dirichlet.rs`
- `src/fileformat.rs`
- `src/dataformat.rs`
- the `lib` folder used for reading KZero's custom data format and training

The [UCI code](https://github.com/andreaslam/TrueZero/blob/main/src/uci.rs) is modified from JW's [monty](https://github.com/jw1912/monty) engine.
