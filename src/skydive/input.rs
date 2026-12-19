//! Tagged OS input executor, listen-only human takeover monitor, and Esc x2 KillSwitch.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// Marker written into `kCGEventSourceUserData` on every synthetic event emitted
/// by the agent so the listen-only monitor can distinguish agent input from user input.
pub const OUR_TAG: i64 = 0x05C7D1FE;

/// macOS virtual keycode for the Escape key.
pub const MACOS_ESC_KEYCODE: u16 = 53;

/// Default time window (in seconds) within which two Escape presses trigger the kill switch.
pub const DEFAULT_KILLSWITCH_WINDOW_SECS: f64 = 1.0;

/// Mouse button identifier for pointer press/release events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

/// Low-level OS input event planned or posted by the input executor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OsEvent {
    MouseMove {
        x: f64,
        y: f64,
        tag: i64,
    },
    MouseDown {
        x: f64,
        y: f64,
        button: MouseButton,
        click_state: u32,
        tag: i64,
    },
    MouseUp {
        x: f64,
        y: f64,
        button: MouseButton,
        click_state: u32,
        tag: i64,
    },
    KeyDown {
        key: String,
        tag: i64,
    },
    KeyUp {
        key: String,
        tag: i64,
    },
    Unicode {
        text: String,
        tag: i64,
    },
    Scroll {
        dx: i32,
        dy: i32,
        tag: i64,
    },
    Sleep {
        ms: u64,
    },
}

impl OsEvent {
    /// Returns the source tag associated with this event, or `None` for `Sleep`.
    pub fn tag(&self) -> Option<i64> {
        match self {
            OsEvent::MouseMove { tag, .. }
            | OsEvent::MouseDown { tag, .. }
            | OsEvent::MouseUp { tag, .. }
            | OsEvent::KeyDown { tag, .. }
            | OsEvent::KeyUp { tag, .. }
            | OsEvent::Unicode { tag, .. }
            | OsEvent::Scroll { tag, .. } => Some(*tag),
            OsEvent::Sleep { .. } => None,
        }
    }
}

/// Tracks currently held keyboard keys (in press order) and held mouse button.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldState {
    pub keys: Vec<String>,
    pub button: Option<MouseButton>,
}

impl HeldState {
    /// Creates an empty `HeldState` with no keys or mouse button held.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a key as held if not already tracked.
    pub fn press_key(&mut self, key: impl Into<String>) {
        let key = key.into();
        if !self.keys.contains(&key) {
            self.keys.push(key);
        }
    }

    /// Removes a key from the held set.
    pub fn release_key(&mut self, key: &str) {
        self.keys.retain(|k| k != key);
    }

    /// Records a mouse button as held.
    pub fn press_mouse(&mut self, button: MouseButton) {
        self.button = Some(button);
    }

    /// Clears any held mouse button.
    pub fn release_mouse(&mut self) {
        self.button = None;
    }

    /// Returns `true` when no keys or mouse buttons are currently held.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.button.is_none()
    }

    /// Emits `KeyUp` events (in reverse press order) followed by `MouseUp` (if held),
    /// each tagged with `OUR_TAG`, and clears all held state.
    pub fn release_all_events(&mut self) -> Vec<OsEvent> {
        let mut events = Vec::with_capacity(self.keys.len() + usize::from(self.button.is_some()));
        for key in self.keys.drain(..).rev() {
            events.push(OsEvent::KeyUp { key, tag: OUR_TAG });
        }
        if let Some(button) = self.button.take() {
            events.push(OsEvent::MouseUp {
                x: 0.0,
                y: 0.0,
                button,
                click_state: 1,
                tag: OUR_TAG,
            });
        }
        events
    }
}

#[derive(Debug, Default)]
struct KillSwitchState {
    last_esc_secs: Option<f64>,
    reason: Option<String>,
}

#[derive(Debug)]
struct KillSwitchInner {
    window_secs: f64,
    stopped: AtomicBool,
    state: Mutex<KillSwitchState>,
}

/// Thread-safe emergency stop triggered by pressing Escape twice within `window_secs`
/// or by an explicit `trigger()` call.
#[derive(Debug, Clone)]
pub struct KillSwitch {
    inner: Arc<KillSwitchInner>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new(DEFAULT_KILLSWITCH_WINDOW_SECS)
    }
}

impl KillSwitch {
    /// Creates a new `KillSwitch` with the given double-Escape detection window in seconds.
    pub fn new(window_secs: f64) -> Self {
        Self {
            inner: Arc::new(KillSwitchInner {
                window_secs: window_secs.max(0.0),
                stopped: AtomicBool::new(false),
                state: Mutex::new(KillSwitchState::default()),
            }),
        }
    }

    /// Returns the configured double-Escape detection window in seconds.
    pub fn window_secs(&self) -> f64 {
        self.inner.window_secs
    }

    /// Feeds an Escape key-down timestamp (`now_secs`).
    /// Returns `true` if two Escape presses occurred within `window_secs` and stopped the switch.
    pub fn on_escape(&self, now_secs: f64) -> bool {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(last) = state.last_esc_secs {
            let dt = now_secs - last;
            if (0.0..=self.inner.window_secs).contains(&dt) {
                if !self.inner.stopped.load(Ordering::Acquire) {
                    state.reason = Some("Esc pressed twice".to_string());
                    self.inner.stopped.store(true, Ordering::Release);
                }
                state.last_esc_secs = None;
                return true;
            }
        }
        state.last_esc_secs = Some(now_secs);
        false
    }

    /// Manually triggers the kill switch with the given reason (preserving the first reason if already stopped).
    pub fn trigger(&self, reason: &str) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.inner.stopped.load(Ordering::Acquire) {
            state.reason = Some(reason.to_string());
            self.inner.stopped.store(true, Ordering::Release);
        }
    }

    /// Returns `true` if the kill switch has been triggered.
    pub fn is_stopped(&self) -> bool {
        self.inner.stopped.load(Ordering::Acquire)
    }

    /// Returns the stop reason if the kill switch has been triggered.
    pub fn reason(&self) -> Option<String> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.reason.clone()
    }

    /// Resets the kill switch to the unstopped state and clears any recorded reason or Escape history.
    pub fn reset(&self) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        self.inner.stopped.store(false, Ordering::Release);
        state.reason = None;
        state.last_esc_secs = None;
    }
}

/// Result of processing a single observed OS input event in `UserInputMonitor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MonitorOutcome {
    /// Event carried `OUR_TAG` and originated from the agent itself.
    IgnoredAgentEvent,
    /// Double-Escape triggered the `KillSwitch`.
    Killed,
    /// Real human input was observed.
    HumanTakeover,
}

/// Listen-only input monitor that distinguishes synthetic `OUR_TAG` events from real human input
/// and forwards untagged Escape presses to `KillSwitch`.
#[derive(Debug, Clone)]
pub struct UserInputMonitor {
    killswitch: KillSwitch,
    pub last_user_input: Option<f64>,
    pub user_events: u64,
}

impl UserInputMonitor {
    /// Creates a new `UserInputMonitor` attached to the given `KillSwitch`.
    pub fn new(killswitch: KillSwitch) -> Self {
        Self {
            killswitch,
            last_user_input: None,
            user_events: 0,
        }
    }

    /// Returns a reference to the underlying `KillSwitch`.
    pub fn killswitch(&self) -> &KillSwitch {
        &self.killswitch
    }

    /// Returns seconds elapsed since the last observed human input, or `f64::INFINITY` if none yet.
    pub fn idle_for(&self, now_secs: f64) -> f64 {
        match self.last_user_input {
            Some(last) => (now_secs - last).max(0.0),
            None => f64::INFINITY,
        }
    }

    /// Processes an observed OS input event.
    ///
    /// - Any event where `source_tag == OUR_TAG` returns `MonitorOutcome::IgnoredAgentEvent`.
    /// - An untagged `"key_down"` with `keycode == Some(MACOS_ESC_KEYCODE)` feeds `KillSwitch::on_escape`;
    ///   if that triggers the kill switch, returns `MonitorOutcome::Killed`.
    /// - Otherwise records the human takeover timestamp, increments `user_events`, and returns
    ///   `MonitorOutcome::HumanTakeover`.
    pub fn handle(
        &mut self,
        kind: &str,
        keycode: Option<u16>,
        source_tag: i64,
        now_secs: f64,
    ) -> MonitorOutcome {
        if source_tag == OUR_TAG {
            return MonitorOutcome::IgnoredAgentEvent;
        }
        if kind == "key_down" && keycode == Some(MACOS_ESC_KEYCODE) && self.killswitch.on_escape(now_secs) {
            return MonitorOutcome::Killed;
        }
        self.last_user_input = Some(now_secs);
        self.user_events += 1;
        MonitorOutcome::HumanTakeover
    }
}

/// Sink for posting synthetic `OsEvent`s to the host OS (or a test/dry-run recorder).
pub trait InputBackend {
    fn name(&self) -> &'static str;
    fn post(&mut self, ev: &OsEvent) -> Result<(), String>;
}

/// Non-injecting backend that records every posted `OsEvent` in order.
#[derive(Debug, Clone, Default)]
pub struct DryRunBackend {
    pub posted: Vec<OsEvent>,
}

impl DryRunBackend {
    /// Creates an empty `DryRunBackend`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns all events posted so far.
    pub fn posted(&self) -> &[OsEvent] {
        &self.posted
    }

    /// Clears all recorded events.
    pub fn clear(&mut self) {
        self.posted.clear();
    }
}

impl InputBackend for DryRunBackend {
    fn name(&self) -> &'static str {
        "dry-run"
    }

    fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
        self.posted.push(ev.clone());
        Ok(())
    }
}

/// Executes sequences of `OsEvent`s against an `InputBackend`, guarding every step with
/// `KillSwitch`, tracking `HeldState`, and releasing all held inputs on stop or error.
#[derive(Debug)]
pub struct Executor<B: InputBackend> {
    backend: B,
    killswitch: KillSwitch,
    held: HeldState,
}

impl<B: InputBackend> Executor<B> {
    /// Creates a new `Executor` wrapping `backend` and `killswitch`.
    pub fn new(backend: B, killswitch: KillSwitch) -> Self {
        Self {
            backend,
            killswitch,
            held: HeldState::new(),
        }
    }

    /// Returns an immutable reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a mutable reference to the underlying backend.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Consumes the executor and returns the underlying backend.
    pub fn into_backend(self) -> B {
        self.backend
    }

    /// Returns a reference to the `KillSwitch`.
    pub fn killswitch(&self) -> &KillSwitch {
        &self.killswitch
    }

    /// Returns a reference to the current `HeldState`.
    pub fn held(&self) -> &HeldState {
        &self.held
    }

    /// Releases every currently held key and mouse button via the backend and returns the
    /// emitted release events. Errors during cleanup release are ignored so all inputs get
    /// an opportunity to release.
    pub fn release_all(&mut self) -> Vec<OsEvent> {
        let events = self.held.release_all_events();
        for ev in &events {
            let _ = self.backend.post(ev);
        }
        events
    }

    /// Executes a single `OsEvent`, checking `KillSwitch` before posting and updating `HeldState`.
    /// Calls `release_all()` if the kill switch is stopped or the backend returns an error.
    pub fn execute_one(&mut self, ev: &OsEvent) -> Result<(), String> {
        if self.killswitch.is_stopped() {
            self.release_all();
            let reason = self
                .killswitch
                .reason()
                .unwrap_or_else(|| "stopped by kill switch".to_string());
            return Err(format!("stopped by kill switch: {reason}"));
        }

        if let Err(err) = self.backend.post(ev) {
            self.release_all();
            return Err(err);
        }

        match ev {
            OsEvent::KeyDown { key, .. } => self.held.press_key(key.clone()),
            OsEvent::KeyUp { key, .. } => self.held.release_key(key),
            OsEvent::MouseDown { button, .. } => self.held.press_mouse(*button),
            OsEvent::MouseUp { .. } => self.held.release_mouse(),
            OsEvent::MouseMove { .. }
            | OsEvent::Unicode { .. }
            | OsEvent::Scroll { .. }
            | OsEvent::Sleep { .. } => {}
        }

        Ok(())
    }

    /// Executes a slice of `OsEvent`s in order, returning the count of posted events on success.
    /// Stops immediately and releases all held inputs if `KillSwitch` triggers or a post fails.
    pub fn execute(&mut self, events: &[OsEvent]) -> Result<usize, String> {
        let mut count = 0;
        for ev in events {
            self.execute_one(ev)?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn constants_match_openskydive_values() {
        assert_eq!(OUR_TAG, 0x05C7_D1FE);
        assert_eq!(MACOS_ESC_KEYCODE, 53);
    }

    #[test]
    fn os_event_serde_roundtrip() {
        let events = vec![
            OsEvent::MouseMove {
                x: 120.5,
                y: 240.25,
                tag: OUR_TAG,
            },
            OsEvent::MouseDown {
                x: 10.0,
                y: 20.0,
                button: MouseButton::Right,
                click_state: 2,
                tag: OUR_TAG,
            },
            OsEvent::MouseUp {
                x: 10.0,
                y: 20.0,
                button: MouseButton::Middle,
                click_state: 1,
                tag: OUR_TAG,
            },
            OsEvent::KeyDown {
                key: "cmd".into(),
                tag: OUR_TAG,
            },
            OsEvent::KeyUp {
                key: "cmd".into(),
                tag: OUR_TAG,
            },
            OsEvent::Unicode {
                text: "hello world".into(),
                tag: OUR_TAG,
            },
            OsEvent::Scroll {
                dx: -3,
                dy: 5,
                tag: OUR_TAG,
            },
            OsEvent::Sleep { ms: 50 },
        ];

        let json = serde_json::to_string(&events).expect("serialize events");
        let decoded: Vec<OsEvent> = serde_json::from_str(&json).expect("deserialize events");
        assert_eq!(decoded, events);
        assert_eq!(events[0].tag(), Some(OUR_TAG));
        assert_eq!(events[7].tag(), None);
    }

    #[test]
    fn our_tag_filtering_ignores_agent_events() {
        let ks = KillSwitch::new(1.0);
        let mut monitor = UserInputMonitor::new(ks.clone());

        assert_eq!(
            monitor.handle("key_down", Some(MACOS_ESC_KEYCODE), OUR_TAG, 1.0),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert_eq!(
            monitor.handle("key_down", Some(MACOS_ESC_KEYCODE), OUR_TAG, 1.1),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert_eq!(
            monitor.handle("mouse_down", None, OUR_TAG, 1.2),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert!(!ks.is_stopped());
        assert_eq!(monitor.user_events, 0);
        assert_eq!(monitor.last_user_input, None);
    }

    #[test]
    fn killswitch_triggers_on_esc_x2_within_window() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.is_stopped());
        assert_eq!(ks.reason(), None);

        assert!(!ks.on_escape(10.0));
        assert!(!ks.is_stopped());

        assert!(ks.on_escape(10.8));
        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("Esc pressed twice"));
    }

    #[test]
    fn killswitch_boundary_at_exact_window_triggers_and_after_window_expires() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.on_escape(5.0));
        // > 1.0s expires the previous Esc, so this becomes the new first press
        assert!(!ks.on_escape(6.01));
        assert!(!ks.is_stopped());

        // Exact boundary (6.01 + 1.0 = 7.01) triggers
        assert!(ks.on_escape(7.01));
        assert!(ks.is_stopped());

        // Reset clears stopped state, reason, and escape timestamp
        ks.reset();
        assert!(!ks.is_stopped());
        assert_eq!(ks.reason(), None);
        assert!(!ks.on_escape(7.5));
        assert!(!ks.is_stopped());
    }

    #[test]
    fn killswitch_manual_trigger_and_thread_safety() {
        let ks = KillSwitch::new(1.0);
        let ks_clone = ks.clone();

        let handle = thread::spawn(move || {
            ks_clone.trigger("user safety halt");
        });
        handle.join().expect("thread join");

        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("user safety halt"));

        // Subsequent trigger preserves the first reason
        ks.trigger("second reason");
        assert_eq!(ks.reason().as_deref(), Some("user safety halt"));
    }

    #[test]
    fn monitor_detects_human_takeover_and_esc_x2_kill() {
        let ks = KillSwitch::new(1.0);
        let mut monitor = UserInputMonitor::new(ks.clone());

        // Non-Esc untagged input -> HumanTakeover
        assert_eq!(
            monitor.handle("mouse_move", None, 0, 2.0),
            MonitorOutcome::HumanTakeover
        );
        assert_eq!(monitor.user_events, 1);
        assert_eq!(monitor.last_user_input, Some(2.0));
        assert!((monitor.idle_for(2.5) - 0.5).abs() < 1e-9);

        // First untagged Esc -> does not kill yet, counts as human input
        assert_eq!(
            monitor.handle("key_down", Some(MACOS_ESC_KEYCODE), 0, 3.0),
            MonitorOutcome::HumanTakeover
        );
        assert!(!ks.is_stopped());
        assert_eq!(monitor.user_events, 2);

        // Agent-tagged Esc in between is ignored and doesn't count
        assert_eq!(
            monitor.handle("key_down", Some(MACOS_ESC_KEYCODE), OUR_TAG, 3.2),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert!(!ks.is_stopped());

        // Second untagged Esc within 1.0s -> Killed
        assert_eq!(
            monitor.handle("key_down", Some(MACOS_ESC_KEYCODE), 0, 3.7),
            MonitorOutcome::Killed
        );
        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("Esc pressed twice"));
    }

    #[test]
    fn held_state_release_all_events_emits_reverse_keys_then_mouse_and_clears() {
        let mut held = HeldState::new();
        held.press_key("cmd");
        held.press_key("shift");
        held.press_key("cmd"); // duplicate press should not duplicate
        held.press_mouse(MouseButton::Left);

        assert_eq!(held.keys, vec!["cmd", "shift"]);
        assert_eq!(held.button, Some(MouseButton::Left));
        assert!(!held.is_empty());

        let released = held.release_all_events();
        assert_eq!(
            released,
            vec![
                OsEvent::KeyUp {
                    key: "shift".into(),
                    tag: OUR_TAG,
                },
                OsEvent::KeyUp {
                    key: "cmd".into(),
                    tag: OUR_TAG,
                },
                OsEvent::MouseUp {
                    x: 0.0,
                    y: 0.0,
                    button: MouseButton::Left,
                    click_state: 1,
                    tag: OUR_TAG,
                },
            ]
        );
        assert!(held.is_empty());
        assert!(held.release_all_events().is_empty());
    }

    #[test]
    fn dry_run_backend_records_all_events_and_executor_updates_held_state() {
        let ks = KillSwitch::new(1.0);
        let backend = DryRunBackend::new();
        let mut exec = Executor::new(backend, ks);

        let plan = vec![
            OsEvent::KeyDown {
                key: "ctrl".into(),
                tag: OUR_TAG,
            },
            OsEvent::MouseDown {
                x: 50.0,
                y: 60.0,
                button: MouseButton::Left,
                click_state: 1,
                tag: OUR_TAG,
            },
            OsEvent::Sleep { ms: 20 },
            OsEvent::Unicode {
                text: "hi".into(),
                tag: OUR_TAG,
            },
            OsEvent::MouseUp {
                x: 50.0,
                y: 60.0,
                button: MouseButton::Left,
                click_state: 1,
                tag: OUR_TAG,
            },
            OsEvent::KeyUp {
                key: "ctrl".into(),
                tag: OUR_TAG,
            },
        ];

        let posted = exec.execute(&plan).expect("dry-run execute succeeds");
        assert_eq!(posted, plan.len());
        assert_eq!(exec.backend().name(), "dry-run");
        assert_eq!(exec.backend().posted(), plan.as_slice());
        assert!(exec.held().is_empty());
    }

    #[test]
    fn executor_aborts_on_killswitch_and_releases_held_inputs() {
        struct TriggerAfterNBackend {
            inner: DryRunBackend,
            killswitch: KillSwitch,
            trigger_on_call: usize,
            calls: usize,
        }

        impl InputBackend for TriggerAfterNBackend {
            fn name(&self) -> &'static str {
                "trigger-after-n"
            }

            fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
                self.calls += 1;
                self.inner.post(ev)?;
                if self.calls == self.trigger_on_call {
                    self.killswitch.trigger("Esc pressed twice");
                }
                Ok(())
            }
        }

        let ks = KillSwitch::new(1.0);
        let backend = TriggerAfterNBackend {
            inner: DryRunBackend::new(),
            killswitch: ks.clone(),
            trigger_on_call: 2,
            calls: 0,
        };
        let mut exec = Executor::new(backend, ks);

        let plan = vec![
            OsEvent::KeyDown {
                key: "alt".into(),
                tag: OUR_TAG,
            },
            OsEvent::MouseDown {
                x: 100.0,
                y: 100.0,
                button: MouseButton::Right,
                click_state: 1,
                tag: OUR_TAG,
            },
            // Should NOT be posted because killswitch was triggered on call 2
            OsEvent::Unicode {
                text: "should-not-type".into(),
                tag: OUR_TAG,
            },
        ];

        let err = exec.execute(&plan).expect_err("must abort on kill switch");
        assert!(err.contains("Esc pressed twice"));
        assert!(exec.held().is_empty());

        // Expected posted sequence: KeyDown(alt), MouseDown(Right), then release_all: KeyUp(alt), MouseUp(Right)
        assert_eq!(
            exec.backend().inner.posted(),
            &[
                OsEvent::KeyDown {
                    key: "alt".into(),
                    tag: OUR_TAG,
                },
                OsEvent::MouseDown {
                    x: 100.0,
                    y: 100.0,
                    button: MouseButton::Right,
                    click_state: 1,
                    tag: OUR_TAG,
                },
                OsEvent::KeyUp {
                    key: "alt".into(),
                    tag: OUR_TAG,
                },
                OsEvent::MouseUp {
                    x: 0.0,
                    y: 0.0,
                    button: MouseButton::Right,
                    click_state: 1,
                    tag: OUR_TAG,
                },
            ]
        );
    }

    #[test]
    fn executor_releases_held_inputs_on_backend_error() {
        struct FailOnSecondBackend {
            posted: Vec<OsEvent>,
            calls: usize,
        }

        impl InputBackend for FailOnSecondBackend {
            fn name(&self) -> &'static str {
                "fail-on-second"
            }

            fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
                self.calls += 1;
                if self.calls == 2 {
                    return Err("synthetic post failure".into());
                }
                self.posted.push(ev.clone());
                Ok(())
            }
        }

        let ks = KillSwitch::new(1.0);
        let backend = FailOnSecondBackend {
            posted: Vec::new(),
            calls: 0,
        };
        let mut exec = Executor::new(backend, ks);

        let plan = vec![
            OsEvent::KeyDown {
                key: "shift".into(),
                tag: OUR_TAG,
            },
            OsEvent::Unicode {
                text: "boom".into(),
                tag: OUR_TAG,
            },
        ];

        let err = exec.execute(&plan).expect_err("must return backend error");
        assert_eq!(err, "synthetic post failure");
        assert!(exec.held().is_empty());
        assert_eq!(
            exec.backend().posted,
            vec![
                OsEvent::KeyDown {
                    key: "shift".into(),
                    tag: OUR_TAG,
                },
                OsEvent::KeyUp {
                    key: "shift".into(),
                    tag: OUR_TAG,
                },
            ]
        );
    }
}
