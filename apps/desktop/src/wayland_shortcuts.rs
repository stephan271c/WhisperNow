use std::{
    io,
    sync::{Arc, mpsc as std_mpsc},
    time::Duration,
};

use ashpd::{
    Error as AshpdError, PortalError,
    desktop::{
        CreateSessionOptions, Session,
        global_shortcuts::{BindShortcutsOptions, GlobalShortcuts, NewShortcut},
    },
};
use futures_util::{FutureExt as _, Stream, StreamExt as _, future, stream};
use tokio::{sync::mpsc, task::AbortHandle, time::Instant};
use whispernow_platform::wayland::shortcut_input_chord;

use crate::{
    input_helper::{ReleaseEvent, ReleaseWatcher},
    portal_identity::PortalIdentity,
    shortcuts::{
        KeyTransition, ShortcutBinding, ShortcutEvent, ShortcutId, ShortcutRegistrar,
        ShortcutRegistrationError, StartedRegistrar,
    },
};

const COMMAND_TIMEOUT: Duration = Duration::from_mins(2);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(5);
const PORTAL_ID_PREFIX: &str = "whispernow-ptt-";
/// How long a repeating shortcut may go without another repeat before it is
/// taken as released: several repeat intervals, well under the repeat delay.
const REPEAT_RELEASE_TIMEOUT: Duration = Duration::from_millis(250);
/// Gives the first repeat time to arrive, and bounds a tap whose release is lost.
const INITIAL_RELEASE_TIMEOUT: Duration = Duration::from_secs(2);
/// The compositor can time a last key repeat just after the key's release.
const STALE_REPEAT_SLACK: Duration = Duration::from_millis(50);
const HELPER_PRESS_SLACK: Duration = Duration::from_millis(50);

pub(crate) fn native_wayland_session() -> bool {
    classify_wayland_session(
        std::env::var("XDG_SESSION_TYPE").ok().as_deref(),
        std::env::var_os("WAYLAND_DISPLAY").is_some(),
    )
}

fn classify_wayland_session(xdg_session_type: Option<&str>, has_wayland_display: bool) -> bool {
    if has_wayland_display {
        return true;
    }
    let Some(session_type) = xdg_session_type else {
        return false;
    };
    session_type.eq_ignore_ascii_case("wayland")
}

enum Command {
    Register {
        binding: ShortcutBinding,
        reply: std_mpsc::SyncSender<Result<(), ShortcutRegistrationError>>,
    },
    Unregister {
        id: ShortcutId,
        reply: std_mpsc::SyncSender<Result<(), ShortcutRegistrationError>>,
    },
    Shutdown {
        reply: std_mpsc::SyncSender<()>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TimedTransition {
    timestamp: Duration,
    id: ShortcutId,
    transition: KeyTransition,
}

impl TimedTransition {
    /// Timestamp order, with a press before a release at the same instant.
    fn order(&self) -> (Duration, bool) {
        (self.timestamp, self.transition == KeyTransition::Released)
    }
}

// A chord id can be reused while its old session's close signal is still queued.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SessionToken(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PortalSignal {
    Transition(TimedTransition),
    ReleaseWatcher(SessionToken, ReleaseEvent),
    SessionClosed(SessionToken),
    Disconnected,
}

trait ShortcutPortal: Send {
    async fn register(
        &mut self,
        binding: &ShortcutBinding,
    ) -> Result<SessionToken, ShortcutRegistrationError>;
    async fn unregister(&mut self, id: ShortcutId) -> Result<(), ShortcutRegistrationError>;
    fn session_closed(&mut self, token: SessionToken) -> Option<ShortcutId>;
    async fn shutdown(&mut self);
}

struct AbortOnDrop(AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct BoundSession {
    id: ShortcutId,
    token: SessionToken,
    session: Arc<Session<GlobalShortcuts>>,
    /// The portal does not emit `Closed` for a session this process closes, so
    /// the watcher would otherwise stay parked for good.
    _closed_watcher: AbortOnDrop,
}

struct AshpdShortcutPortal {
    proxy: Arc<GlobalShortcuts>,
    session: Option<BoundSession>,
    next_session_token: u64,
    signals: mpsc::UnboundedSender<PortalSignal>,
    releases: ReleaseWatcher,
}

impl AshpdShortcutPortal {
    async fn connect()
    -> Result<(Self, mpsc::UnboundedReceiver<PortalSignal>), ShortcutRegistrationError> {
        let proxy = Arc::new(GlobalShortcuts::new().await.map_err(map_portal_error)?);
        let (signals, receiver) = mpsc::unbounded_channel();
        let transition_signals = signals.clone();
        let transition_proxy = Arc::clone(&proxy);
        tokio::spawn(async move {
            let (Ok(activated), Ok(deactivated)) = (
                transition_proxy.receive_activated().await,
                transition_proxy.receive_deactivated().await,
            ) else {
                let _ = transition_signals.send(PortalSignal::Disconnected);
                return;
            };
            let presses = activated.filter_map(|event| {
                future::ready(
                    parse_portal_id(event.shortcut_id()).map(|id| TimedTransition {
                        timestamp: event.timestamp(),
                        id,
                        transition: KeyTransition::Pressed,
                    }),
                )
            });
            let releases = deactivated.filter_map(|event| {
                future::ready(
                    parse_portal_id(event.shortcut_id()).map(|id| TimedTransition {
                        timestamp: event.timestamp(),
                        id,
                        transition: KeyTransition::Released,
                    }),
                )
            });
            forward_ordered_transitions(presses, releases, &transition_signals).await;
        });
        Ok((
            Self {
                proxy,
                session: None,
                next_session_token: 1,
                signals,
                releases: ReleaseWatcher::new(),
            },
            receiver,
        ))
    }

    async fn bind(
        &self,
        session: &Session<GlobalShortcuts>,
        binding: &ShortcutBinding,
    ) -> Result<(), ShortcutRegistrationError> {
        let portal_id = portal_id(binding.id);
        let shortcut = NewShortcut::new(&portal_id, "Record with WhisperNow")
            .preferred_trigger(Some(binding.portal_trigger().as_str()));
        let request = self
            .proxy
            .bind_shortcuts(session, &[shortcut], None, BindShortcutsOptions::default())
            .await
            .map_err(map_portal_error)?;
        let response = request.response().map_err(map_portal_error)?;
        if response
            .shortcuts()
            .iter()
            .any(|bound| bound.id() == portal_id)
        {
            Ok(())
        } else {
            Err(ShortcutRegistrationError::PermissionDenied)
        }
    }
}

impl ShortcutPortal for AshpdShortcutPortal {
    async fn register(
        &mut self,
        binding: &ShortcutBinding,
    ) -> Result<SessionToken, ShortcutRegistrationError> {
        if let Some(session) = &self.session {
            return if session.id == binding.id {
                Ok(session.token)
            } else {
                Err(ShortcutRegistrationError::ConflictOrUnsupported)
            };
        }
        let session = self
            .proxy
            .create_session(CreateSessionOptions::default())
            .await
            .map_err(map_portal_error)?;
        if let Err(error) = self.bind(&session, binding).await {
            let _ = session.close().await;
            return Err(error);
        }
        let session = Arc::new(session);
        let closed_session = Arc::clone(&session);
        let closed_signals = self.signals.clone();
        let token = SessionToken(self.next_session_token);
        self.next_session_token += 1;
        let closed_watcher = tokio::spawn(async move {
            let Ok(mut closed) = closed_session.receive_closed().await else {
                let _ = closed_signals.send(PortalSignal::Disconnected);
                return;
            };
            if closed.next().await.is_some() {
                let _ = closed_signals.send(PortalSignal::SessionClosed(token));
            }
        })
        .abort_handle();
        self.session = Some(BoundSession {
            id: binding.id,
            token,
            session,
            _closed_watcher: AbortOnDrop(closed_watcher),
        });
        let shortcut = binding.shortcut.clone();
        let chord = tokio::task::spawn_blocking(move || shortcut_input_chord(&shortcut))
            .await
            .unwrap_or_else(|error| Err(io::Error::other(error)));
        let signals = self.signals.clone();
        match chord {
            Ok(chord) => self.releases.watch(&chord, move |event| {
                let _ = signals.send(PortalSignal::ReleaseWatcher(token, event));
            }),
            Err(error) => {
                tracing::warn!(%error, "the shortcut's input codes could not be resolved");
                let _ = signals.send(PortalSignal::ReleaseWatcher(
                    token,
                    ReleaseEvent::Unavailable,
                ));
            }
        }
        Ok(token)
    }

    async fn unregister(&mut self, id: ShortcutId) -> Result<(), ShortcutRegistrationError> {
        let Some(bound) = self.session.take_if(|bound| bound.id == id) else {
            return Ok(());
        };
        self.releases.stop();
        bound.session.close().await.map_err(map_portal_error)
    }

    fn session_closed(&mut self, token: SessionToken) -> Option<ShortcutId> {
        let bound = self.session.take_if(|bound| bound.token == token)?;
        self.releases.stop();
        Some(bound.id)
    }

    async fn shutdown(&mut self) {
        self.releases.stop();
        if let Some(bound) = self.session.take() {
            let _ = bound.session.close().await;
        }
    }
}

pub(crate) struct WaylandShortcutRegistrar {
    commands: mpsc::UnboundedSender<Command>,
}

impl WaylandShortcutRegistrar {
    /// Registers the portal identity first: the shortcut actor makes this process's first
    /// portal call.
    ///
    /// The actor runs on Tauri's runtime, which outlives every portal user: ashpd opens the
    /// process's one D-Bus connection on the first portal call and zbus runs its reader on the
    /// calling runtime, so a private runtime that ended (after a failed connect, or when
    /// shortcuts shut down first) would leave the output and notification portals waiting on
    /// a dead connection.
    pub(crate) fn spawn(
        identity: PortalIdentity,
        events: mpsc::UnboundedSender<ShortcutEvent>,
    ) -> StartedRegistrar {
        let (commands, receiver) = mpsc::unbounded_channel();
        let (ready, ready_receiver) = std_mpsc::sync_channel(1);
        tauri::async_runtime::spawn(async move {
            identity.register().await;
            match AshpdShortcutPortal::connect().await {
                Ok((portal, signals)) => {
                    let _ = ready.send(Ok(()));
                    actor_loop(portal, receiver, signals, events).await;
                }
                Err(error) => {
                    let _ = ready.send(Err(error));
                }
            }
        });
        let failure = match ready_receiver.recv_timeout(STARTUP_TIMEOUT) {
            Ok(result) => result.err(),
            Err(_) => Some(ShortcutRegistrationError::PortalUnavailable),
        };
        StartedRegistrar {
            registrar: Arc::new(Self { commands }),
            failure,
        }
    }

    fn request(
        &self,
        make_command: impl FnOnce(
            std_mpsc::SyncSender<Result<(), ShortcutRegistrationError>>,
        ) -> Command,
    ) -> Result<(), ShortcutRegistrationError> {
        let (reply, receiver) = std_mpsc::sync_channel(1);
        self.commands
            .send(make_command(reply))
            .map_err(|_| ShortcutRegistrationError::PortalUnavailable)?;
        receiver
            .recv_timeout(COMMAND_TIMEOUT)
            .unwrap_or(Err(ShortcutRegistrationError::PortalUnavailable))
    }
}

impl ShortcutRegistrar for WaylandShortcutRegistrar {
    fn register(&self, binding: &ShortcutBinding) -> Result<(), ShortcutRegistrationError> {
        self.request(|reply| Command::Register {
            binding: binding.clone(),
            reply,
        })
    }

    fn unregister(&self, binding: &ShortcutBinding) -> Result<(), ShortcutRegistrationError> {
        self.request(|reply| Command::Unregister {
            id: binding.id,
            reply,
        })
    }

    /// Each registration opens a portal session the compositor may ask the user to approve, and
    /// the actor holds one session, so only the recording shortcut is registered. Cancelling
    /// goes through the overlay button and the tray.
    fn supports_transient_shortcuts(&self) -> bool {
        false
    }

    /// The actor answers once its session is closed; after that the channel is closed and
    /// a second shutdown returns at once.
    fn shutdown(&self) {
        let (reply, receiver) = std_mpsc::sync_channel(1);
        let _ = self.commands.send(Command::Shutdown { reply });
        let _ = receiver.recv_timeout(Duration::from_secs(5));
    }
}

impl Drop for WaylandShortcutRegistrar {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// GNOME reports each key repeat of a held shortcut as another `Activated`,
/// the first after the repeat delay and then at the repeat interval, and it
/// sometimes drops the `Deactivated` that ends the hold. Only the first
/// activation is forwarded as a press. The key release helper, when installed,
/// reports the release itself. Without a matching helper press, a pause in activations
/// is taken as release; the first activation gets a longer grace period.
#[derive(Default)]
struct HeldShortcut {
    held: Option<Hold>,
    key_release: Option<KeyRelease>,
    helper_ready: bool,
    helper_pressed_at: Option<Duration>,
}

struct Hold {
    pressed_at: Duration,
    deadline: Option<Instant>,
}

struct KeyRelease {
    at: Duration,
    /// Whether it ended a hold, whose activations still queued are then stale.
    ended_hold: bool,
}

impl HeldShortcut {
    fn portal(
        &mut self,
        TimedTransition {
            timestamp,
            transition,
            ..
        }: TimedTransition,
        now: Instant,
    ) -> Vec<KeyTransition> {
        match transition {
            KeyTransition::Pressed => self.activated(timestamp, now),
            KeyTransition::Released => released_if(self.deactivated(timestamp)),
        }
    }

    fn helper(&mut self, event: ReleaseEvent, now: Instant) -> Vec<KeyTransition> {
        let ended_hold = match event {
            ReleaseEvent::Released(at) => self.key_released(at),
            ReleaseEvent::Ready => {
                self.helper_ready = true;
                false
            }
            ReleaseEvent::Held(at) => {
                self.helper_pressed_at = Some(at);
                if self.helper_ready
                    && let Some(hold) = &mut self.held
                    && hold.pressed_at.abs_diff(at) <= HELPER_PRESS_SLACK
                {
                    hold.deadline = None;
                }
                false
            }
            ReleaseEvent::Unavailable => {
                self.helper_ready = false;
                self.helper_pressed_at = None;
                if let Some(hold) = &mut self.held {
                    hold.deadline = Some(now + INITIAL_RELEASE_TIMEOUT);
                }
                tracing::warn!(
                    "shortcut releases rely on activation timeouts; input monitoring is unavailable"
                );
                false
            }
        };
        released_if(ended_hold)
    }

    /// The transitions an activation at portal time `at` stands for: a press,
    /// nothing for a repeat, or a press and its release when the helper saw a
    /// tap released before the portal reported its press.
    fn activated(&mut self, at: Duration, now: Instant) -> Vec<KeyTransition> {
        let pressed_at = self.held.as_ref().map_or(at, |hold| hold.pressed_at);
        let helper_still_held = self.helper_pressed_at.is_some_and(|helper_press| {
            self.key_release
                .as_ref()
                .is_none_or(|release| helper_press > release.at)
        });
        let helper_tracks_hold =
            self.helper_ready && helper_still_held && self.helper_matches(pressed_at);
        let matching_press = self.helper_matches(at);
        if let Some(hold) = &mut self.held {
            hold.deadline = (!helper_tracks_hold).then_some(now + REPEAT_RELEASE_TIMEOUT);
            return Vec::new();
        }
        match &mut self.key_release {
            Some(release)
                if release.ended_hold
                    && at <= release.at + STALE_REPEAT_SLACK
                    && !(helper_still_held && matching_press) =>
            {
                Vec::new()
            }
            Some(release) if at <= release.at && (!self.helper_ready || matching_press) => {
                release.ended_hold = true;
                vec![KeyTransition::Pressed, KeyTransition::Released]
            }
            _ => {
                self.held = Some(Hold {
                    pressed_at: at,
                    deadline: (!helper_tracks_hold).then_some(now + INITIAL_RELEASE_TIMEOUT),
                });
                vec![KeyTransition::Pressed]
            }
        }
    }

    /// Whether the helper's release at `at` ends a hold, so it is news.
    fn key_released(&mut self, at: Duration) -> bool {
        let ended_hold = self.held.as_ref().is_some_and(|hold| {
            hold.pressed_at <= at && (!self.helper_ready || self.helper_matches(hold.pressed_at))
        });
        if ended_hold {
            self.held = None;
        }
        self.record_release(at, ended_hold);
        ended_hold
    }

    /// Whether the shortcut was still held, so the portal's release is news.
    fn deactivated(&mut self, at: Duration) -> bool {
        let ended_hold = self.held.as_ref().is_some_and(|hold| hold.pressed_at <= at);
        if ended_hold {
            self.held = None;
        }
        self.record_release(at, ended_hold);
        ended_hold
    }

    fn record_release(&mut self, at: Duration, ended_hold: bool) {
        if self
            .key_release
            .as_ref()
            .is_some_and(|release| release.at > at)
        {
            return;
        }
        let already_reported = self.key_release.as_ref().is_some_and(|release| {
            release.ended_hold
                && (self
                    .helper_pressed_at
                    .is_some_and(|pressed_at| pressed_at <= release.at)
                    || at.abs_diff(release.at) <= STALE_REPEAT_SLACK)
        });
        self.key_release = Some(KeyRelease {
            at,
            ended_hold: ended_hold || already_reported,
        });
    }

    fn forget(&mut self) {
        self.held = None;
        self.key_release = None;
        self.helper_ready = false;
        self.helper_pressed_at = None;
    }

    fn helper_matches(&self, at: Duration) -> bool {
        self.helper_pressed_at
            .is_some_and(|pressed_at| pressed_at.abs_diff(at) <= HELPER_PRESS_SLACK)
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.held.as_ref().and_then(|hold| hold.deadline)
    }

    fn expire(&mut self, now: Instant) -> bool {
        self.held
            .take_if(|hold| hold.deadline.is_some_and(|deadline| deadline <= now))
            .is_some()
    }
}

fn released_if(ended_hold: bool) -> Vec<KeyTransition> {
    Vec::from_iter(ended_hold.then_some(KeyTransition::Released))
}

async fn sleep_until(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => future::pending().await,
    }
}

async fn actor_loop<P: ShortcutPortal>(
    mut portal: P,
    mut commands: mpsc::UnboundedReceiver<Command>,
    mut signals: mpsc::UnboundedReceiver<PortalSignal>,
    events: mpsc::UnboundedSender<ShortcutEvent>,
) {
    let mut active = None;
    let mut held = HeldShortcut::default();
    loop {
        tokio::select! {
            () = sleep_until(held.next_deadline()) => {
                if held.expire(Instant::now()) && let Some((id, _)) = active {
                    let _ = events.send(ShortcutEvent::Transition {
                        id,
                        transition: KeyTransition::Released,
                    });
                }
            }
            command = commands.recv() => {
                let Some(command) = command else { break; };
                match command {
                    Command::Register { binding, reply } => {
                        let id = binding.id;
                        let result = portal.register(&binding).await;
                        let result = result.map(|token| {
                            if active != Some((id, token)) {
                                held.forget();
                                active = Some((id, token));
                            }
                        });
                        let _ = reply.send(result);
                    }
                    Command::Unregister { id, reply } => {
                        let result = portal.unregister(id).await;
                        if result.is_ok() && active.is_some_and(|(active_id, _)| active_id == id) {
                            active = None;
                            held.forget();
                        }
                        let _ = reply.send(result);
                    }
                    Command::Shutdown { reply } => {
                        portal.shutdown().await;
                        let _ = reply.send(());
                        break;
                    }
                }
            }
            signal = signals.recv() => {
                match signal.unwrap_or(PortalSignal::Disconnected) {
                    PortalSignal::Transition(timed) => {
                        if let Some((id, _)) = active
                            && id == timed.id
                        {
                            for transition in held.portal(timed, Instant::now()) {
                                let _ = events.send(ShortcutEvent::Transition { id, transition });
                            }
                        }
                    }
                    PortalSignal::ReleaseWatcher(token, event) => {
                        if let Some((id, active_token)) = active
                            && active_token == token
                        {
                            for transition in held.helper(event, Instant::now()) {
                                let _ = events.send(ShortcutEvent::Transition { id, transition });
                            }
                        }
                    }
                    PortalSignal::SessionClosed(token) => {
                        if let Some(id) = portal.session_closed(token)
                            && active == Some((id, token))
                        {
                            active = None;
                            held.forget();
                            notify_capability_lost(
                                &events,
                                ShortcutRegistrationError::SessionClosed,
                            );
                        }
                    }
                    PortalSignal::Disconnected => {
                        notify_capability_lost(
                            &events,
                            ShortcutRegistrationError::PortalUnavailable,
                        );
                        break;
                    }
                }
            }
        }
    }
    portal.shutdown().await;
}

enum Arrival {
    Transition(TimedTransition),
    Ended,
}

/// Transitions already queued are sorted by compositor timestamp before they are forwarded, so
/// a fast tap cannot deliver its release ahead of its press. Either stream ending reports the
/// portal as disconnected.
async fn forward_ordered_transitions(
    first: impl Stream<Item = TimedTransition>,
    second: impl Stream<Item = TimedTransition>,
    signals: &mpsc::UnboundedSender<PortalSignal>,
) {
    let merged = stream::select(
        first
            .map(Arrival::Transition)
            .chain(stream::once(future::ready(Arrival::Ended))),
        second
            .map(Arrival::Transition)
            .chain(stream::once(future::ready(Arrival::Ended))),
    );
    let mut merged = std::pin::pin!(merged);
    let mut batch = Vec::new();
    while let Some(Arrival::Transition(next)) = merged.next().await {
        batch.push(next);
        let mut ended = false;
        while let Some(queued) = merged.next().now_or_never() {
            match queued {
                Some(Arrival::Transition(transition)) => batch.push(transition),
                Some(Arrival::Ended) | None => {
                    ended = true;
                    break;
                }
            }
        }
        batch.sort_by_key(TimedTransition::order);
        for transition in batch.drain(..) {
            if signals.send(PortalSignal::Transition(transition)).is_err() {
                return;
            }
        }
        if ended {
            break;
        }
    }
    let _ = signals.send(PortalSignal::Disconnected);
}

fn notify_capability_lost(
    events: &mpsc::UnboundedSender<ShortcutEvent>,
    error: ShortcutRegistrationError,
) {
    let _ = events.send(ShortcutEvent::CapabilityLost(error));
}

fn portal_id(id: ShortcutId) -> String {
    format!("{PORTAL_ID_PREFIX}{:08x}", id.0)
}

fn parse_portal_id(value: &str) -> Option<ShortcutId> {
    value
        .strip_prefix(PORTAL_ID_PREFIX)
        .and_then(|value| u32::from_str_radix(value, 16).ok())
        .map(ShortcutId)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "map_err supplies the owned portal error; it is logged here and only its category crosses the boundary"
)]
fn map_portal_error(error: AshpdError) -> ShortcutRegistrationError {
    tracing::warn!(%error, "shortcut portal request failed");
    match error {
        AshpdError::Response(_)
        | AshpdError::Portal(PortalError::NotAllowed(_) | PortalError::Cancelled(_)) => {
            ShortcutRegistrationError::PermissionDenied
        }
        _ => ShortcutRegistrationError::PortalUnavailable,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;

    #[derive(Default)]
    struct FakePortal {
        registered: Arc<Mutex<Option<(ShortcutId, SessionToken)>>>,
        next_session_token: u64,
        unregister_error: Option<ShortcutRegistrationError>,
        deny: Arc<AtomicBool>,
        stopped: Arc<AtomicBool>,
    }

    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the fake portal answers at once"
    )]
    impl ShortcutPortal for FakePortal {
        async fn register(
            &mut self,
            binding: &ShortcutBinding,
        ) -> Result<SessionToken, ShortcutRegistrationError> {
            if self.deny.load(Ordering::Acquire) {
                return Err(ShortcutRegistrationError::PermissionDenied);
            }
            let mut registered = self.registered.lock().expect("registered");
            if let Some((id, token)) = *registered {
                return if id == binding.id {
                    Ok(token)
                } else {
                    Err(ShortcutRegistrationError::ConflictOrUnsupported)
                };
            }
            self.next_session_token += 1;
            let token = SessionToken(self.next_session_token);
            *registered = Some((binding.id, token));
            Ok(token)
        }

        async fn unregister(&mut self, id: ShortcutId) -> Result<(), ShortcutRegistrationError> {
            let _ = self
                .registered
                .lock()
                .expect("registered")
                .take_if(|(registered, _)| *registered == id);
            self.unregister_error.map_or(Ok(()), Err)
        }

        fn session_closed(&mut self, token: SessionToken) -> Option<ShortcutId> {
            self.registered
                .lock()
                .expect("registered")
                .take_if(|(_, registered)| *registered == token)
                .map(|(id, _)| id)
        }

        async fn shutdown(&mut self) {
            *self.registered.lock().expect("registered") = None;
            self.stopped.store(true, Ordering::Release);
        }
    }

    fn binding(id: u32) -> ShortcutBinding {
        ShortcutBinding {
            id: ShortcutId(id),
            ..crate::shortcuts::binding(&whispernow_domain::Shortcut::default())
        }
    }

    struct Actor {
        commands: mpsc::UnboundedSender<Command>,
        signals: mpsc::UnboundedSender<PortalSignal>,
        events: mpsc::UnboundedReceiver<ShortcutEvent>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Actor {
        fn spawn(portal: FakePortal) -> Self {
            let (commands, command_rx) = mpsc::unbounded_channel();
            let (signals, signal_rx) = mpsc::unbounded_channel();
            let (events, event_rx) = mpsc::unbounded_channel();
            let task = tokio::spawn(actor_loop(portal, command_rx, signal_rx, events));
            Self {
                commands,
                signals,
                events: event_rx,
                task,
            }
        }

        async fn register(&self, id: u32) -> Result<(), ShortcutRegistrationError> {
            let (reply, response) = std_mpsc::sync_channel(1);
            self.commands
                .send(Command::Register {
                    binding: binding(id),
                    reply,
                })
                .expect("register");
            tokio::task::spawn_blocking(move || response.recv().expect("register reply"))
                .await
                .expect("reply worker")
        }

        async fn unregister(&self, id: u32) -> Result<(), ShortcutRegistrationError> {
            let (reply, response) = std_mpsc::sync_channel(1);
            self.commands
                .send(Command::Unregister {
                    id: ShortcutId(id),
                    reply,
                })
                .expect("unregister");
            tokio::task::spawn_blocking(move || response.recv().expect("unregister reply"))
                .await
                .expect("reply worker")
        }

        async fn expect(&mut self, id: u32, transition: KeyTransition) {
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(2), self.events.recv())
                    .await
                    .expect("transition in time"),
                Some(ShortcutEvent::Transition {
                    id: ShortcutId(id),
                    transition,
                })
            );
        }

        async fn finish(self) {
            let Self {
                commands,
                signals,
                task,
                ..
            } = self;
            drop(commands);
            task.await.expect("actor");
            drop(signals);
        }
    }

    #[test]
    fn a_stopped_actor_reports_the_portal_unavailable() {
        let (commands, receiver) = mpsc::unbounded_channel();
        drop(receiver);
        let registrar = WaylandShortcutRegistrar { commands };
        assert_eq!(
            registrar.register(&binding(1)),
            Err(ShortcutRegistrationError::PortalUnavailable)
        );
        assert_eq!(
            registrar.unregister(&binding(1)),
            Err(ShortcutRegistrationError::PortalUnavailable)
        );

        let shortcuts = crate::shortcuts::Shortcuts::new(
            Arc::new(registrar),
            Some(crate::shortcuts::RecordingBinding {
                mode: whispernow_domain::RecordingMode::Hold,
                binding: binding(1),
            }),
            Arc::new(|| true),
            Some(ShortcutRegistrationError::PermissionDenied),
        );
        shortcuts.register_persisted();
        assert!(!shortcuts.registration_active());
        assert_eq!(
            shortcuts.failure(),
            Some(ShortcutRegistrationError::PermissionDenied)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn denial_and_session_replacement_are_explicit() {
        let deny = Arc::new(AtomicBool::new(true));
        let mut actor = Actor::spawn(FakePortal {
            deny: Arc::clone(&deny),
            ..FakePortal::default()
        });

        assert_eq!(
            actor.register(1).await,
            Err(ShortcutRegistrationError::PermissionDenied)
        );
        deny.store(false, Ordering::Release);
        actor.register(1).await.expect("registered");
        actor
            .signals
            .send(PortalSignal::SessionClosed(SessionToken(1)))
            .expect("closed");
        assert_eq!(
            actor.events.recv().await,
            Some(ShortcutEvent::CapabilityLost(
                ShortcutRegistrationError::SessionClosed
            ))
        );
        actor.register(2).await.expect("binding changed");
        actor.unregister(2).await.expect("binding changed");
        actor.register(2).await.expect("binding changed");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1000,
                2,
                KeyTransition::Pressed,
            )))
            .expect("new session press");
        actor.expect(2, KeyTransition::Pressed).await;
        actor
            .signals
            .send(PortalSignal::SessionClosed(SessionToken(2)))
            .expect("old session closed");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1100,
                2,
                KeyTransition::Released,
            )))
            .expect("new session release");
        actor.expect(2, KeyTransition::Released).await;
        actor.finish().await;
    }

    #[tokio::test]
    async fn a_second_shortcut_is_refused_and_the_first_keeps_working() {
        let mut actor = Actor::spawn(FakePortal::default());
        actor.register(1).await.expect("registered");
        assert_eq!(
            actor.register(2).await,
            Err(ShortcutRegistrationError::ConflictOrUnsupported)
        );
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1000,
                1,
                KeyTransition::Pressed,
            )))
            .expect("press");
        actor.expect(1, KeyTransition::Pressed).await;
        actor.finish().await;
    }

    #[tokio::test]
    async fn a_transition_for_another_shortcut_is_ignored() {
        let mut actor = Actor::spawn(FakePortal::default());
        actor.register(1).await.expect("registered");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1000,
                2,
                KeyTransition::Pressed,
            )))
            .expect("other press");
        actor
            .signals
            .send(PortalSignal::SessionClosed(SessionToken(1)))
            .expect("closed");

        assert_eq!(
            actor.events.recv().await,
            Some(ShortcutEvent::CapabilityLost(
                ShortcutRegistrationError::SessionClosed
            ))
        );
        actor.finish().await;
    }

    #[tokio::test]
    async fn a_lost_portal_connection_reports_the_capability_lost_and_stops_the_actor() {
        let stopped = Arc::new(AtomicBool::new(false));
        let mut actor = Actor::spawn(FakePortal {
            stopped: Arc::clone(&stopped),
            ..FakePortal::default()
        });
        actor.register(1).await.expect("registered");
        actor
            .signals
            .send(PortalSignal::Disconnected)
            .expect("disconnected");

        assert_eq!(
            actor.events.recv().await,
            Some(ShortcutEvent::CapabilityLost(
                ShortcutRegistrationError::PortalUnavailable
            ))
        );
        actor.task.await.expect("actor");
        assert!(stopped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn a_closed_signal_channel_is_a_lost_portal_connection() {
        let stopped = Arc::new(AtomicBool::new(false));
        let mut actor = Actor::spawn(FakePortal {
            stopped: Arc::clone(&stopped),
            ..FakePortal::default()
        });
        drop(actor.signals);

        assert_eq!(
            actor.events.recv().await,
            Some(ShortcutEvent::CapabilityLost(
                ShortcutRegistrationError::PortalUnavailable
            ))
        );
        actor.task.await.expect("actor");
        assert!(stopped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn dropping_the_guard_aborts_the_parked_watcher() {
        let alive = Arc::new(());
        let held = Arc::clone(&alive);
        let watcher = tokio::spawn(async move {
            future::pending::<()>().await;
            drop(held);
        });
        let guard = AbortOnDrop(watcher.abort_handle());
        tokio::task::yield_now().await;
        assert_eq!(Arc::strong_count(&alive), 2);

        drop(guard);
        assert!(watcher.await.expect_err("aborted").is_cancelled());
        assert_eq!(Arc::strong_count(&alive), 1);
    }

    #[tokio::test]
    async fn a_release_from_the_old_binding_cannot_end_the_new_hold() {
        let stopped = Arc::new(AtomicBool::new(false));
        let mut actor = Actor::spawn(FakePortal {
            stopped: Arc::clone(&stopped),
            ..FakePortal::default()
        });
        actor.register(1).await.expect("binding changed");
        actor.unregister(1).await.expect("binding changed");
        actor.register(2).await.expect("binding changed");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1000,
                2,
                KeyTransition::Pressed,
            )))
            .expect("new press");
        actor.expect(2, KeyTransition::Pressed).await;
        actor
            .signals
            .send(PortalSignal::ReleaseWatcher(
                SessionToken(1),
                ReleaseEvent::Released(Duration::from_millis(1100)),
            ))
            .expect("old helper release");
        actor
            .signals
            .send(PortalSignal::SessionClosed(SessionToken(1)))
            .expect("old session closed");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1200,
                2,
                KeyTransition::Released,
            )))
            .expect("new release");
        actor.expect(2, KeyTransition::Released).await;
        actor.finish().await;
        assert!(stopped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn a_failed_unregister_does_not_carry_the_old_hold_into_the_new_binding() {
        let mut actor = Actor::spawn(FakePortal {
            unregister_error: Some(ShortcutRegistrationError::PortalUnavailable),
            ..FakePortal::default()
        });
        for id in [1, 2] {
            actor.register(id).await.expect("registered");
            actor
                .signals
                .send(PortalSignal::Transition(timed(
                    1000 * u64::from(id),
                    id,
                    KeyTransition::Pressed,
                )))
                .expect("press");
            actor.expect(id, KeyTransition::Pressed).await;
            if id == 1 {
                assert_eq!(
                    actor.unregister(id).await,
                    Err(ShortcutRegistrationError::PortalUnavailable)
                );
            }
        }
        actor.finish().await;
    }

    #[tokio::test]
    async fn an_old_watcher_cannot_disable_a_replacement_for_the_same_shortcut() {
        let mut actor = Actor::spawn(FakePortal::default());
        actor.register(1).await.expect("binding changed");
        actor.unregister(1).await.expect("binding changed");
        actor.register(1).await.expect("binding changed");
        actor
            .signals
            .send(PortalSignal::ReleaseWatcher(
                SessionToken(2),
                ReleaseEvent::Ready,
            ))
            .expect("ready");
        actor
            .signals
            .send(PortalSignal::ReleaseWatcher(
                SessionToken(2),
                ReleaseEvent::Held(Duration::from_secs(1)),
            ))
            .expect("matching helper press");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1000,
                1,
                KeyTransition::Pressed,
            )))
            .expect("press");
        actor.expect(1, KeyTransition::Pressed).await;
        actor
            .signals
            .send(PortalSignal::ReleaseWatcher(
                SessionToken(1),
                ReleaseEvent::Unavailable,
            ))
            .expect("old exit");
        actor
            .signals
            .send(PortalSignal::ReleaseWatcher(
                SessionToken(1),
                ReleaseEvent::Released(Duration::from_millis(1100)),
            ))
            .expect("old release");
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                1500,
                1,
                KeyTransition::Pressed,
            )))
            .expect("repeat");
        assert!(
            tokio::time::timeout(
                REPEAT_RELEASE_TIMEOUT + Duration::from_millis(100),
                actor.events.recv()
            )
            .await
            .is_err()
        );
        actor
            .signals
            .send(PortalSignal::Transition(timed(
                2000,
                1,
                KeyTransition::Released,
            )))
            .expect("release");
        actor.expect(1, KeyTransition::Released).await;
        actor.finish().await;
    }

    #[test]
    fn repeats_are_not_presses_and_a_pause_in_them_releases() {
        let start = Instant::now();
        let at = Duration::from_millis;
        let mut held = HeldShortcut::default();

        assert_eq!(held.activated(at(0), start), [KeyTransition::Pressed]);
        assert_eq!(held.next_deadline(), Some(start + INITIAL_RELEASE_TIMEOUT));
        let repeat = start + Duration::from_millis(500);
        assert_eq!(held.activated(at(500), repeat), []);
        assert_eq!(held.next_deadline(), Some(repeat + REPEAT_RELEASE_TIMEOUT));
        assert!(!held.expire(repeat + Duration::from_millis(30)));

        assert!(held.expire(repeat + REPEAT_RELEASE_TIMEOUT));
        // The portal's late release changes nothing, and the next press is new.
        assert!(!held.deactivated(at(800)));
        assert_eq!(held.activated(at(2000), repeat), [KeyTransition::Pressed]);
        assert!(held.deactivated(at(2100)));
    }

    #[test]
    fn a_ready_helper_keeps_a_hold_active_when_key_repeats_pause() {
        let now = Instant::now();
        let mut held = HeldShortcut::default();
        held.helper(ReleaseEvent::Ready, now);
        held.helper(ReleaseEvent::Held(Duration::ZERO), now);
        assert_eq!(
            held.activated(Duration::ZERO, now),
            [KeyTransition::Pressed]
        );
        assert_eq!(held.activated(Duration::from_millis(500), now), []);
        assert_eq!(held.next_deadline(), None);
        assert!(!held.expire(now + INITIAL_RELEASE_TIMEOUT));
        assert!(held.key_released(Duration::from_secs(3)));
    }

    #[test]
    fn a_matching_helper_press_clears_the_fallback_and_its_exit_restores_it() {
        let now = Instant::now();
        let mut held = HeldShortcut::default();
        held.activated(Duration::ZERO, now);
        assert!(held.next_deadline().is_some());
        held.helper(ReleaseEvent::Ready, now);
        assert!(held.next_deadline().is_some());
        held.helper(ReleaseEvent::Held(Duration::ZERO), now);
        assert_eq!(held.next_deadline(), None);
        held.helper(ReleaseEvent::Unavailable, now);
        assert_eq!(held.next_deadline(), Some(now + INITIAL_RELEASE_TIMEOUT));
        assert!(held.expire(now + INITIAL_RELEASE_TIMEOUT));
    }

    #[test]
    fn an_unmatched_helper_press_or_release_does_not_override_the_portal_hold() {
        let now = Instant::now();
        let mut held = HeldShortcut::default();
        held.helper(ReleaseEvent::Ready, now);
        held.activated(Duration::from_secs(1), now);
        held.helper(ReleaseEvent::Held(Duration::from_secs(2)), now);
        assert!(!held.key_released(Duration::from_millis(2100)));
        assert_eq!(held.next_deadline(), Some(now + INITIAL_RELEASE_TIMEOUT));
        assert!(held.expire(now + INITIAL_RELEASE_TIMEOUT));
    }

    #[test]
    fn a_short_released_tap_cannot_restart_from_a_stale_repeat() {
        let now = Instant::now();
        let mut held = HeldShortcut::default();
        held.helper(ReleaseEvent::Ready, now);
        held.helper(ReleaseEvent::Held(Duration::ZERO), now);
        assert_eq!(
            held.activated(Duration::ZERO, now),
            [KeyTransition::Pressed]
        );
        assert_eq!(
            held.portal(timed(20, 1, KeyTransition::Released), now),
            [KeyTransition::Released]
        );
        assert!(!held.key_released(Duration::from_millis(22)));
        assert_eq!(held.activated(Duration::from_millis(40), now), []);
        held.helper(ReleaseEvent::Held(Duration::from_millis(60)), now);
        assert_eq!(
            held.activated(Duration::from_millis(60), now),
            [KeyTransition::Pressed]
        );
        assert_eq!(held.next_deadline(), None);
        assert!(held.key_released(Duration::from_millis(90)));
    }

    #[test]
    fn a_short_tap_with_no_helper_or_release_has_a_bounded_fallback() {
        let now = Instant::now();
        let mut held = HeldShortcut::default();
        held.activated(Duration::ZERO, now);
        assert!(!held.expire(now + INITIAL_RELEASE_TIMEOUT - Duration::from_millis(1)));
        assert!(held.expire(now + INITIAL_RELEASE_TIMEOUT));
        assert_eq!(
            held.activated(Duration::from_secs(3), now),
            [KeyTransition::Pressed]
        );
    }

    #[test]
    fn the_helper_ends_a_hold_and_its_queued_repeats_are_stale() {
        let now = Instant::now();
        let at = Duration::from_millis;
        let mut held = HeldShortcut::default();

        assert_eq!(held.activated(at(1000), now), [KeyTransition::Pressed]);
        assert_eq!(held.activated(at(1500), now), []);
        assert!(held.key_released(at(1600)));
        assert_eq!(held.next_deadline(), None);
        // Repeats timed before, or just after, the release were already queued.
        assert_eq!(held.activated(at(1590), now), []);
        assert_eq!(held.activated(at(1620), now), []);
        assert!(!held.deactivated(at(1700)));
        assert_eq!(held.activated(at(3000), now), [KeyTransition::Pressed]);
    }

    #[test]
    fn a_tap_released_before_its_press_arrives_is_a_press_and_a_release() {
        let now = Instant::now();
        let at = Duration::from_millis;
        let mut held = HeldShortcut::default();

        assert!(!held.key_released(at(1080)));
        assert_eq!(
            held.activated(at(1000), now),
            [KeyTransition::Pressed, KeyTransition::Released]
        );
        assert!(!held.deactivated(at(1100)));
        assert_eq!(held.activated(at(2000), now), [KeyTransition::Pressed]);
        // A release reported for an earlier hold does not end this one.
        assert!(!held.key_released(at(1990)));
        assert!(held.key_released(at(2100)));
    }

    #[tokio::test]
    async fn a_hold_whose_release_is_dropped_still_ends_when_its_repeats_stop() {
        let mut actor = Actor::spawn(FakePortal::default());
        actor.register(1).await.expect("registered");

        for millis in [0, 500, 530] {
            actor
                .signals
                .send(PortalSignal::Transition(timed(
                    millis,
                    1,
                    KeyTransition::Pressed,
                )))
                .expect("activation");
        }
        actor.expect(1, KeyTransition::Pressed).await;
        actor.expect(1, KeyTransition::Released).await;
        actor.finish().await;
    }

    fn timed(millis: u64, id: u32, transition: KeyTransition) -> TimedTransition {
        TimedTransition {
            timestamp: Duration::from_millis(millis),
            id: ShortcutId(id),
            transition,
        }
    }

    #[tokio::test]
    async fn queued_portal_transitions_are_forwarded_in_timestamp_order() {
        let presses = stream::iter([
            timed(10, 1, KeyTransition::Pressed),
            timed(30, 1, KeyTransition::Pressed),
        ]);
        let releases = stream::iter([
            timed(20, 1, KeyTransition::Released),
            timed(40, 1, KeyTransition::Released),
        ]);
        let (signals, mut received) = mpsc::unbounded_channel();

        // The release stream is serviced first, as an independent task could be.
        forward_ordered_transitions(releases, presses, &signals).await;

        let mut forwarded = Vec::new();
        while let Ok(signal) = received.try_recv() {
            forwarded.push(signal);
        }
        assert_eq!(
            forwarded,
            [
                PortalSignal::Transition(timed(10, 1, KeyTransition::Pressed)),
                PortalSignal::Transition(timed(20, 1, KeyTransition::Released)),
                PortalSignal::Transition(timed(30, 1, KeyTransition::Pressed)),
                PortalSignal::Transition(timed(40, 1, KeyTransition::Released)),
                PortalSignal::Disconnected,
            ]
        );
    }

    #[tokio::test]
    async fn a_release_with_the_same_timestamp_follows_its_press() {
        let (signals, mut received) = mpsc::unbounded_channel();

        forward_ordered_transitions(
            stream::iter([timed(7, 3, KeyTransition::Released)]),
            stream::iter([timed(7, 3, KeyTransition::Pressed)]),
            &signals,
        )
        .await;

        assert_eq!(
            received.try_recv(),
            Ok(PortalSignal::Transition(timed(
                7,
                3,
                KeyTransition::Pressed
            )))
        );
        assert_eq!(
            received.try_recv(),
            Ok(PortalSignal::Transition(timed(
                7,
                3,
                KeyTransition::Released
            )))
        );
    }

    #[test]
    fn portal_ids_are_bounded_and_round_trip() {
        let id = ShortcutId(u32::MAX);
        assert_eq!(parse_portal_id(&portal_id(id)), Some(id));
        assert_eq!(parse_portal_id("another-app"), None);
    }

    #[test]
    fn native_wayland_wins_even_when_xwayland_is_also_available() {
        assert!(classify_wayland_session(Some("wayland"), true));
        assert!(classify_wayland_session(Some("x11"), true));
        assert!(!classify_wayland_session(Some("x11"), false));
        assert!(!classify_wayland_session(None, false));
    }
}
