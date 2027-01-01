//! Lichess account, event stream and matchmaking.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use flume::Sender;
use futures_util::StreamExt;
use litchee::{
    api::gameplay::{
        board::{LichessGameEventInfo, LichessIncomingEvent},
        challenges::{
            LichessChallenge, LichessChallengeColor, LichessChallengeStatus, LichessTimeControl,
        },
    },
    error::ApiErrorKind,
    model::{LichessColor, LichessTitle, LichessVariantKey},
    LichessClient, LichessError,
};
use rand::seq::SliceRandom;
use tokio::time::sleep;
use tzrust::{executor::Packet, selfplay::CollectorMessage};

use super::{game, BoxError, Config};

const EVENT_STREAM_RECONNECT_DELAY: Duration = Duration::from_secs(2);

/// How often to look for an online bot to challenge while no game is being played.
const MATCHMAKING_INTERVAL: Duration = Duration::from_secs(2 * 60);
/// Outgoing challenges sent per matchmaking round.
const CHALLENGES_PER_ROUND: usize = 1;
/// Do not challenge the same bot again within this time.
const CHALLENGE_COOLDOWN: Duration = Duration::from_secs(30 * 60);
const CHALLENGE_RATED: bool = true;

/// After a `429`, no challenges are sent for this long (Lichess asks for at least a minute);
/// each further `429` in a row doubles the pause, up to `RATE_LIMIT_MAX_PAUSE`.
const RATE_LIMIT_PAUSE: Duration = Duration::from_secs(60);
const RATE_LIMIT_MAX_PAUSE: Duration = Duration::from_secs(30 * 60);
/// Pause after Lichess reports the daily bot-vs-bot game cap ("... games against other bots
/// today ..."); the cap is per rolling day, so retry hourly.
const BOT_DAILY_CAP_PAUSE: Duration = Duration::from_secs(60 * 60);

/// At most this many finished games against the same opponent within `OPPONENT_WINDOW`.
/// Over the limit, rematches are not offered, their challenges are declined and they are not
/// challenged.
const MAX_GAMES_PER_OPPONENT: usize = 3;
const OPPONENT_WINDOW: Duration = Duration::from_secs(60 * 60);
/// How long the rating changes from games against a bot decide whether we play it again
/// (`Bot::rating_to_gain`).
const RATING_CHANGE_WINDOW: Duration = Duration::from_secs(24 * 60 * 60);
/// Longest wait for Lichess to report the rating change of a finished game.
const RATING_CHANGE_TIMEOUT: Duration = Duration::from_secs(10);
/// Game slots kept free for human challengers: bot challenges and matchmaking only use the
/// other `MAX_CONCURRENT_GAMES - HUMAN_RESERVED_SLOTS` slots.
const HUMAN_RESERVED_SLOTS: usize = 1;

/// Clock (initial seconds, increment seconds) for each outgoing challenge, picked at random.
const TIME_CONTROLS: [(u32, u32); 4] = [(1_800, 0), (600, 5), (180, 2), (60, 0)];

/// State shared by the event loop, matchmaking and every game.
pub struct Bot {
    pub client: LichessClient,
    pub username: String,
    pub tensor_send: Sender<Packet>,
    /// `Some` only when finished games are recorded for training.
    pub collector: Option<Sender<CollectorMessage>>,
    max_games: usize,
    /// Ids of the games that currently have a worker.
    games: Mutex<HashSet<String>>,
    /// End times of recent finished games, keyed by lowercase opponent name.
    opponent_games: Mutex<HashMap<String, Vec<Instant>>>,
    /// Recent rating changes, as Lichess reported them.
    rating_changes: Mutex<Vec<RatingChange>>,
    /// Outgoing challenges are held back until this time after a rate limit.
    challenge_pause: Mutex<ChallengePause>,
}

struct RatingChange {
    game: String,
    /// Lowercase.
    opponent: String,
    change: i64,
    at: Instant,
}

#[derive(Default)]
struct ChallengePause {
    until: Option<Instant>,
    /// Consecutive rate-limited challenges, for the exponential back-off.
    strikes: u32,
}

impl Bot {
    pub fn active_games(&self) -> usize {
        self.games.lock().unwrap().len()
    }

    /// Records the change of our rating from a `gameFinish` event; 0 for a casual game.
    pub fn note_rating_change(&self, game: &LichessGameEventInfo) {
        let opponent = game.other.get("opponent").and_then(|o| o["id"].as_str());
        let (Some(id), Some(opponent)) = (&game.game_id, opponent) else {
            return;
        };
        let change = game.other.get("ratingDiff").and_then(|diff| diff.as_i64());
        let mut changes = self.rating_changes.lock().unwrap();
        changes.retain(|change| change.at.elapsed() < RATING_CHANGE_WINDOW);
        changes.push(RatingChange {
            game: id.clone(),
            opponent: opponent.to_lowercase(),
            change: change.unwrap_or(0),
            at: Instant::now(),
        });
    }

    /// Whether to play the bot `opponent` again: our recent games against it raised our rating in
    /// total, or there are none.
    pub fn rating_to_gain(&self, opponent: &str) -> bool {
        let opponent = opponent.to_lowercase();
        let changes = self.rating_changes.lock().unwrap();
        let changes: Vec<i64> = changes
            .iter()
            .filter(|c| c.opponent == opponent && c.at.elapsed() < RATING_CHANGE_WINDOW)
            .map(|c| c.change)
            .collect();
        changes.is_empty() || changes.iter().sum::<i64>() > 0
    }

    /// Waits for the rating change of `game`, which Lichess reports just after the game ends.
    /// Returns `None` if it does not come.
    pub async fn rating_change(&self, game: &str) -> Option<i64> {
        let start = Instant::now();
        while start.elapsed() < RATING_CHANGE_TIMEOUT {
            let change = {
                let changes = self.rating_changes.lock().unwrap();
                changes.iter().find(|c| c.game == game).map(|c| c.change)
            };
            if change.is_some() {
                return change;
            }
            sleep(Duration::from_millis(100)).await;
        }
        None
    }

    /// Records a finished game against `opponent`.
    pub fn record_game(&self, opponent: &str) {
        self.opponent_games
            .lock()
            .unwrap()
            .entry(opponent.to_lowercase())
            .or_default()
            .push(Instant::now());
    }

    /// Time left before challenges may be sent again, if they are paused.
    pub fn challenge_pause_left(&self) -> Option<Duration> {
        let pause = self.challenge_pause.lock().unwrap();
        pause
            .until
            .and_then(|until| until.checked_duration_since(Instant::now()))
    }

    /// Updates the challenge back-off from the result of sending a challenge.
    pub fn note_challenge_result<T>(&self, result: &Result<T, LichessError>) {
        let mut pause = self.challenge_pause.lock().unwrap();
        let wait = match result {
            Ok(_) => {
                pause.strikes = 0;
                return;
            }
            Err(error) => match challenge_backoff(error, pause.strikes) {
                Some(wait) => wait,
                None => return,
            },
        };
        pause.strikes += 1;
        pause.until = Some(Instant::now() + wait);
        eprintln!(
            "[Lichess] Rate limited by Lichess; pausing outgoing challenges for {} s.",
            wait.as_secs()
        );
    }

    /// Whether `opponent` already played `MAX_GAMES_PER_OPPONENT` games within `OPPONENT_WINDOW`.
    pub fn opponent_limit_reached(&self, opponent: &str) -> bool {
        let mut history = self.opponent_games.lock().unwrap();
        history.retain(|_, times| {
            times.retain(|at| at.elapsed() < OPPONENT_WINDOW);
            !times.is_empty()
        });
        history
            .get(&opponent.to_lowercase())
            .is_some_and(|times| times.len() >= MAX_GAMES_PER_OPPONENT)
    }
}

/// Removes a game from `Bot::games` when its worker ends, however it ends.
struct GameSlot {
    bot: Arc<Bot>,
    id: String,
}

impl Drop for GameSlot {
    fn drop(&mut self) {
        self.bot.games.lock().unwrap().remove(&self.id);
    }
}

pub async fn run(
    config: &Config,
    tensor_send: Sender<Packet>,
    collector: Option<Sender<CollectorMessage>>,
) -> Result<(), BoxError> {
    let client = LichessClient::builder().token(&config.token).build()?;
    let profile = client.account().profile().await?;
    println!("[Lichess] Logged in as {}.", profile.user.username);

    let bot = Arc::new(Bot {
        client,
        username: profile.user.username,
        tensor_send,
        collector,
        max_games: config.max_concurrent_games,
        games: Mutex::new(HashSet::new()),
        opponent_games: Mutex::new(HashMap::new()),
        rating_changes: Mutex::new(Vec::new()),
        challenge_pause: Mutex::new(ChallengePause::default()),
    });

    let matchmaking = tokio::spawn(matchmaking_loop(Arc::clone(&bot)));
    tokio::select! {
        result = event_loop(Arc::clone(&bot)) => result,
        result = matchmaking => Err(format!("matchmaking stopped: {result:?}").into()),
    }
}

async fn event_loop(bot: Arc<Bot>) -> Result<(), BoxError> {
    loop {
        match bot.client.bot().stream_events().await {
            Ok(mut events) => {
                println!("[Lichess] Event stream connected.");
                while let Some(event) = events.next().await {
                    match event {
                        Ok(LichessIncomingEvent::Challenge { challenge }) => {
                            handle_challenge(&bot, &challenge).await
                        }
                        Ok(LichessIncomingEvent::GameStart { game }) => {
                            match (game.game_id.or(game.id), game.color) {
                                (Some(id), Some(color)) => start_game(&bot, id, color).await,
                                _ => eprintln!("[Lichess] gameStart without id or colour."),
                            }
                        }
                        Ok(LichessIncomingEvent::GameFinish { game }) => {
                            bot.note_rating_change(&game)
                        }
                        Ok(_) => {}
                        Err(error) => {
                            eprintln!("[Lichess] Event stream error: {error}");
                            break;
                        }
                    }
                }
                eprintln!("[Lichess] Event stream ended; reconnecting.");
            }
            Err(error) => eprintln!("[Lichess] Could not open the event stream: {error}"),
        }
        sleep(EVENT_STREAM_RECONNECT_DELAY).await;
    }
}

async fn handle_challenge(bot: &Bot, challenge: &LichessChallenge) {
    // the event stream also reports our own outgoing challenges; anonymous (logged-out)
    // challengers have no `challenger` and are accepted too
    let incoming = challenge.direction.as_deref() != Some("out")
        && !challenge
            .challenger
            .as_ref()
            .is_some_and(|user| user.name.eq_ignore_ascii_case(&bot.username));
    if !incoming || !matches!(challenge.status, LichessChallengeStatus::Created) {
        return;
    }
    // `None` for anonymous players: they cannot be told apart, so the per-opponent limit
    // does not apply to them
    let challenger_name = challenge.challenger.as_ref().map(|user| user.name.as_str());
    let challenger = challenger_name.unwrap_or("<anonymous>");

    let from_bot = challenge
        .challenger
        .as_ref()
        .is_some_and(|user| user.title == Some(LichessTitle::Bot));
    let slots = if from_bot {
        bot_slots(bot.max_games)
    } else {
        bot.max_games
    };

    let variant = challenge.variant.as_ref().and_then(|variant| variant.key);
    let decline_reason = if !matches!(
        variant,
        None | Some(LichessVariantKey::Standard) | Some(LichessVariantKey::FromPosition)
    ) {
        Some("standard")
    } else if !has_real_time_clock(challenge) {
        Some("timeControl")
    } else if bot.active_games() >= slots
        || challenger_name.is_some_and(|name| {
            bot.opponent_limit_reached(name) || (from_bot && !bot.rating_to_gain(name))
        })
    {
        Some("later")
    } else {
        None
    };

    let challenges = bot.client.challenges();
    let result = match decline_reason {
        Some(reason) => {
            println!(
                "[Lichess] Declining challenge {} from {challenger} ({reason}).",
                challenge.id
            );
            challenges.decline(&challenge.id, Some(reason)).await
        }
        None => {
            println!(
                "[Lichess] Accepting challenge {} from {challenger} ({}).",
                challenge.id,
                if from_bot { "bot" } else { "human" }
            );
            challenges.accept(&challenge.id, None).await
        }
    };
    if let Err(error) = result {
        eprintln!(
            "[Lichess] Could not answer challenge {}: {error}",
            challenge.id
        );
    }
}

/// Whether `challenge` is played with a real-time clock. Unlimited and correspondence games
/// can stay open for days after the opponent leaves; each holds a game slot all that time, and
/// matchmaking only runs while no game is active.
fn has_real_time_clock(challenge: &LichessChallenge) -> bool {
    matches!(
        challenge.time_control,
        Some(LichessTimeControl::Clock { .. })
    )
}

/// Game slots open to bots; the rest are kept for humans.
fn bot_slots(max_games: usize) -> usize {
    max_games.saturating_sub(HUMAN_RESERVED_SLOTS)
}

async fn start_game(bot: &Arc<Bot>, id: String, color: LichessColor) {
    {
        let mut games = bot.games.lock().unwrap();
        // Lichess repeats gameStart for ongoing games when the event stream reconnects
        if games.contains(&id) {
            return;
        }
        if games.len() >= bot.max_games {
            drop(games);
            eprintln!("[Lichess] Too many concurrent games; aborting game {id}.");
            if let Err(error) = bot.client.bot().abort(&id).await {
                eprintln!("[Lichess] Could not abort game {id}: {error}");
            }
            return;
        }
        games.insert(id.clone());
    }
    let slot = GameSlot {
        bot: Arc::clone(bot),
        id,
    };
    tokio::spawn(async move {
        println!("[Lichess] Game {} started as {color:?}.", slot.id);
        if let Err(error) = game::run_game(&slot.bot, &slot.id, color).await {
            eprintln!("[Lichess] Game {} error: {error}", slot.id);
        }
        println!("[Lichess] Game {} ended.", slot.id);
    });
}

/// Challenges online bots while no game is being played.
/// How long to hold back challenges after `error`, or `None` if it is not a rate limit.
/// `strikes` is the number of rate-limited challenges in a row before this one.
fn challenge_backoff(error: &LichessError, strikes: u32) -> Option<Duration> {
    let LichessError::Api(error) = error else {
        return None;
    };
    // the daily bot-vs-bot cap comes with its own message (and may not be a 429)
    if error
        .message
        .as_deref()
        .is_some_and(|message| message.contains("against other bots today"))
    {
        return Some(BOT_DAILY_CAP_PAUSE);
    }
    let ApiErrorKind::RateLimited { retry_after_secs } = error.kind else {
        return None;
    };
    Some(rate_limit_pause(strikes, retry_after_secs))
}

/// `RATE_LIMIT_PAUSE` doubled per earlier strike, capped, but never shorter than `Retry-After`.
fn rate_limit_pause(strikes: u32, retry_after_secs: Option<u64>) -> Duration {
    let backoff = RATE_LIMIT_PAUSE
        .saturating_mul(1 << strikes.min(16))
        .min(RATE_LIMIT_MAX_PAUSE);
    backoff.max(Duration::from_secs(retry_after_secs.unwrap_or(0)))
}

async fn matchmaking_loop(bot: Arc<Bot>) {
    let mut last_challenged: HashMap<String, Instant> = HashMap::new();
    let mut interval = tokio::time::interval(MATCHMAKING_INTERVAL);
    loop {
        interval.tick().await;
        if bot.active_games() > 0 || bot.challenge_pause_left().is_some() {
            continue;
        }
        last_challenged.retain(|_, at| at.elapsed() < CHALLENGE_COOLDOWN);
        if let Err(error) = challenge_online_bots(&bot, &mut last_challenged).await {
            eprintln!("[Lichess] Matchmaking error: {error}");
        }
    }
}

async fn challenge_online_bots(
    bot: &Bot,
    last_challenged: &mut HashMap<String, Instant>,
) -> Result<(), BoxError> {
    let mut candidates = Vec::new();
    let mut online = bot.client.bot().online(None).await?;
    while let Some(user) = online.next().await {
        match user {
            Ok(user)
                if !user.username.eq_ignore_ascii_case(&bot.username)
                    && !last_challenged.contains_key(&user.username)
                    && !bot.opponent_limit_reached(&user.username)
                    && bot.rating_to_gain(&user.username) =>
            {
                candidates.push(user.username)
            }
            Ok(_) => {}
            Err(error) => eprintln!("[Lichess] Error reading the online bot list: {error}"),
        }
    }
    candidates.shuffle(&mut rand::thread_rng());
    candidates.truncate(CHALLENGES_PER_ROUND.min(bot_slots(bot.max_games)));

    for username in candidates {
        if bot.challenge_pause_left().is_some() {
            break;
        }
        let (initial, increment) = *TIME_CONTROLS
            .choose(&mut rand::thread_rng())
            .expect("time controls are not empty");
        println!(
            "[Lichess] Challenging {username} ({}+{increment}).",
            initial / 60
        );
        last_challenged.insert(username.clone(), Instant::now());
        let result = bot
            .client
            .challenges()
            .challenge(&username)
            .color(LichessChallengeColor::Random)
            .rated(CHALLENGE_RATED)
            .clock(initial, increment)
            .send()
            .await;
        bot.note_challenge_result(&result);
        if let Err(error) = result {
            eprintln!("[Lichess] Could not challenge {username}: {error}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_bot() -> Bot {
        Bot {
            client: LichessClient::builder().token("test").build().unwrap(),
            username: "us".into(),
            tensor_send: flume::bounded(1).0,
            collector: None,
            max_games: 1,
            games: Mutex::new(HashSet::new()),
            opponent_games: Mutex::new(HashMap::new()),
            rating_changes: Mutex::new(Vec::new()),
            challenge_pause: Mutex::new(ChallengePause::default()),
        }
    }

    #[test]
    fn opponent_limit_counts_games_per_opponent_case_insensitively() {
        let bot = test_bot();
        for _ in 0..MAX_GAMES_PER_OPPONENT - 1 {
            bot.record_game("SomeBot");
        }
        assert!(!bot.opponent_limit_reached("somebot"));
        bot.record_game("somebot");
        assert!(bot.opponent_limit_reached("SOMEBOT"));
        assert!(!bot.opponent_limit_reached("OtherBot"));
    }

    /// Whether we play on against a bot after games in which Lichess changed our rating like this
    /// (`None`: a casual game).
    fn plays_on(changes: &[Option<i32>]) -> bool {
        let bot = test_bot();
        for (game, change) in changes.iter().enumerate() {
            let mut json = serde_json::json!({
                "gameId": format!("game{game}"),
                "color": "white",
                "opponent": {"id": "rival", "username": "Rival", "rating": 1900}
            });
            if let Some(change) = change {
                json["ratingDiff"] = (*change).into();
            }
            bot.note_rating_change(&serde_json::from_value(json).unwrap());
        }
        bot.rating_to_gain("Rival")
    }

    #[test]
    fn plays_a_bot_again_only_while_our_rating_rises() {
        assert!(plays_on(&[]), "not played yet");
        assert!(plays_on(&[Some(12)]), "won");
        assert!(plays_on(&[Some(4)]), "drew with a stronger bot");
        assert!(plays_on(&[Some(11), Some(-3)]), "still ahead over both games");
        assert!(!plays_on(&[Some(-1)]), "lost to a much stronger bot");
        assert!(!plays_on(&[Some(5), Some(-6)]), "behind over both games");
        assert!(!plays_on(&[Some(0)]), "beat a bot too weak to gain from");
        assert!(!plays_on(&[None]), "casual: no rating to gain");
    }

    #[test]
    fn rating_changes_are_per_opponent() {
        let bot = test_bot();
        let game = r#"{"gameId":"g","ratingDiff":-6,"opponent":{"id":"rival","username":"Rival"}}"#;
        bot.note_rating_change(&serde_json::from_str(game).unwrap());
        assert!(!bot.rating_to_gain("RIVAL"));
        assert!(bot.rating_to_gain("stranger"));
    }

    fn challenge_with_time_control(time_control: &str) -> LichessChallenge {
        serde_json::from_str(&format!(
            r#"{{"id":"c","url":"u","status":"created","timeControl":{time_control}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn only_challenges_with_a_real_time_clock_have_one() {
        assert!(has_real_time_clock(&challenge_with_time_control(
            r#"{"type":"clock","limit":60,"increment":0,"show":"1+0"}"#
        )));
        assert!(!has_real_time_clock(&challenge_with_time_control(
            r#"{"type":"unlimited"}"#
        )));
        assert!(!has_real_time_clock(&challenge_with_time_control(
            r#"{"type":"correspondence","daysPerTurn":2}"#
        )));
    }

    #[test]
    fn rate_limit_pause_doubles_up_to_the_cap_and_honours_retry_after() {
        assert_eq!(rate_limit_pause(0, None), RATE_LIMIT_PAUSE);
        assert_eq!(rate_limit_pause(1, None), RATE_LIMIT_PAUSE * 2);
        assert_eq!(rate_limit_pause(50, None), RATE_LIMIT_MAX_PAUSE);
        assert_eq!(rate_limit_pause(0, Some(600)), Duration::from_secs(600));
    }
}
