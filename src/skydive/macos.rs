//! Live macOS CoreGraphics input backend and global double-Escape kill switch monitor.
//!
//! Pure event-translation helpers (keycodes, modifier flags, UTF-16 chunking, mouse button
//! mapping, scroll axis mapping, and tap event routing) are compiled on all targets so they
//! can be unit-tested without injecting live OS input.

use crate::skydive::input::{MonitorOutcome, MouseButton, UserInputMonitor, OUR_TAG};

/// Distinctive tag written to `CGEventSource` `userData` (and `EVENT_SOURCE_USER_DATA`)
/// on every synthetic event emitted by `MacOsBackend` so the listen-only monitor can
/// distinguish agent-generated events from real human input.
pub const OWN_EVENT_TAG: i64 = OUR_TAG;

/// Maximum number of UTF-16 code units sent in a single `CGEventKeyboardSetUnicodeString` call.
/// macOS accepts up to 20 UTF-16 units per keyboard event reliably across applications.
pub const MAX_UNICODE_CHUNK_UTF16: usize = 20;

// ---------------------------------------------------------------------------
// Pure, platform-independent event construction & mapping helpers
// ---------------------------------------------------------------------------

/// Modifier bitmask values matching macOS `CGEventFlags` constants.
pub mod modifier_bits {
    pub const NONE: u64 = 0;
    pub const ALPHA_SHIFT: u64 = 0x0001_0000;
    pub const SHIFT: u64 = 0x0002_0000;
    pub const CONTROL: u64 = 0x0004_0000;
    pub const ALTERNATE: u64 = 0x0008_0000;
    pub const COMMAND: u64 = 0x0010_0000;
    pub const SECONDARY_FN: u64 = 0x0080_0000;
}

/// Platform-independent description of a mouse press/release event for pure testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseEventKind {
    LeftDown,
    LeftUp,
    RightDown,
    RightUp,
    OtherDown,
    OtherUp,
}

/// Pure specification of a macOS mouse button event before CoreGraphics FFI construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MouseEventSpec {
    pub kind: MouseEventKind,
    pub button: MouseButton,
    pub click_state: i64,
}

/// Maps `(is_down, button, click_state)` into a validated [`MouseEventSpec`].
/// `click_state` is clamped to at least `1` (single click).
pub fn mouse_event_spec(is_down: bool, button: MouseButton, click_state: u32) -> MouseEventSpec {
    let kind = match (is_down, button) {
        (true, MouseButton::Left) => MouseEventKind::LeftDown,
        (false, MouseButton::Left) => MouseEventKind::LeftUp,
        (true, MouseButton::Right) => MouseEventKind::RightDown,
        (false, MouseButton::Right) => MouseEventKind::RightUp,
        (true, MouseButton::Middle) => MouseEventKind::OtherDown,
        (false, MouseButton::Middle) => MouseEventKind::OtherUp,
    };
    MouseEventSpec {
        kind,
        button,
        click_state: i64::from(click_state.max(1)),
    }
}

/// Maps `(dx, dy)` scroll deltas to CoreGraphics `(wheel1_vertical, wheel2_horizontal)`.
pub fn scroll_wheel_deltas(dx: i32, dy: i32) -> (i32, i32) {
    (dy, dx)
}

/// Splits `text` into UTF-16 code-unit chunks of at most `max_units` (clamped to `>= 2` so
/// surrogate pairs always fit), never splitting a Unicode scalar value across chunk boundaries.
pub fn split_utf16_chunks(text: &str, max_units: usize) -> Vec<Vec<u16>> {
    if text.is_empty() {
        return Vec::new();
    }
    let limit = max_units.max(2);
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut buf = [0u16; 2];

    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut buf);
        if !current.is_empty() && current.len() + encoded.len() > limit {
            chunks.push(std::mem::take(&mut current));
        }
        current.extend_from_slice(encoded);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Maps a logical key name (case-insensitive) to a macOS virtual keycode (`kVK_*`).
///
/// Covers ANSI US letters, digits, punctuation, modifiers, navigation, and F1–F20.
pub fn key_name_to_macos_keycode(key: &str) -> Option<u16> {
    let normalized = key.trim().to_ascii_lowercase();
    let code = match normalized.as_str() {
        // ANSI letters
        "a" => 0x00,
        "s" => 0x01,
        "d" => 0x02,
        "f" => 0x03,
        "h" => 0x04,
        "g" => 0x05,
        "z" => 0x06,
        "x" => 0x07,
        "c" => 0x08,
        "v" => 0x09,
        "b" => 0x0B,
        "q" => 0x0C,
        "w" => 0x0D,
        "e" => 0x0E,
        "r" => 0x0F,
        "y" => 0x10,
        "t" => 0x11,
        "o" => 0x1F,
        "u" => 0x20,
        "i" => 0x22,
        "p" => 0x23,
        "l" => 0x25,
        "j" => 0x26,
        "k" => 0x28,
        "n" => 0x2D,
        "m" => 0x2E,

        // ANSI digits
        "1" => 0x12,
        "2" => 0x13,
        "3" => 0x14,
        "4" => 0x15,
        "6" => 0x16,
        "5" => 0x17,
        "9" => 0x19,
        "7" => 0x1A,
        "8" => 0x1C,
        "0" => 0x1D,

        // ANSI punctuation
        "=" | "equal" | "plus" | "+" => 0x18,
        "-" | "minus" => 0x1B,
        "]" | "rightbracket" => 0x1E,
        "[" | "leftbracket" => 0x21,
        "'" | "quote" => 0x27,
        ";" | "semicolon" => 0x29,
        "\\" | "backslash" => 0x2A,
        "," | "comma" => 0x2B,
        "/" | "slash" => 0x2C,
        "." | "period" => 0x2F,
        "`" | "grave" => 0x32,

        // Special & editing keys
        "return" | "enter" => 0x24,
        "tab" => 0x30,
        "space" | " " => 0x31,
        "delete" | "backspace" => 0x33,
        "escape" | "esc" => 0x35,
        "help" => 0x72,
        "home" => 0x73,
        "pageup" | "page_up" | "pgup" => 0x74,
        "forwarddelete" | "forward_delete" | "fwddelete" => 0x75,
        "end" => 0x77,
        "pagedown" | "page_down" | "pgdn" => 0x79,
        "left" | "leftarrow" | "left_arrow" => 0x7B,
        "right" | "rightarrow" | "right_arrow" => 0x7C,
        "down" | "downarrow" | "down_arrow" => 0x7D,
        "up" | "uparrow" | "up_arrow" => 0x7E,

        // Modifiers
        "cmd" | "command" | "super" | "meta" | "leftcmd" | "leftcommand" => 0x37,
        "rightcmd" | "rightcommand" | "right_cmd" | "right_command" => 0x36,
        "shift" | "leftshift" | "left_shift" => 0x38,
        "rightshift" | "right_shift" => 0x3C,
        "capslock" | "caps_lock" => 0x39,
        "option" | "alt" | "leftoption" | "leftalt" | "left_option" | "left_alt" => 0x3A,
        "rightoption" | "rightalt" | "right_option" | "right_alt" => 0x3D,
        "ctrl" | "control" | "leftctrl" | "leftcontrol" | "left_ctrl" | "left_control" => 0x3B,
        "rightctrl" | "rightcontrol" | "right_ctrl" | "right_control" => 0x3E,
        "fn" | "function" => 0x3F,

        // Function keys
        "f1" => 0x7A,
        "f2" => 0x78,
        "f3" => 0x63,
        "f4" => 0x76,
        "f5" => 0x60,
        "f6" => 0x61,
        "f7" => 0x62,
        "f8" => 0x64,
        "f9" => 0x65,
        "f10" => 0x6D,
        "f11" => 0x67,
        "f12" => 0x6F,
        "f13" => 0x69,
        "f14" => 0x6B,
        "f15" => 0x71,
        "f16" => 0x6A,
        "f17" => 0x40,
        "f18" => 0x4F,
        "f19" => 0x50,
        "f20" => 0x5A,

        _ => return None,
    };
    Some(code)
}

/// Returns the macOS `CGEventFlags` bitmask for a modifier key name, or `0` for non-modifiers.
pub fn modifier_flag_bits(key: &str) -> u64 {
    match key.trim().to_ascii_lowercase().as_str() {
        "cmd" | "command" | "super" | "meta" | "leftcmd" | "leftcommand" | "rightcmd"
        | "rightcommand" | "right_cmd" | "right_command" => modifier_bits::COMMAND,
        "shift" | "leftshift" | "left_shift" | "rightshift" | "right_shift" => modifier_bits::SHIFT,
        "option" | "alt" | "leftoption" | "leftalt" | "left_option" | "left_alt"
        | "rightoption" | "rightalt" | "right_option" | "right_alt" => modifier_bits::ALTERNATE,
        "ctrl" | "control" | "leftctrl" | "leftcontrol" | "left_ctrl" | "left_control"
        | "rightctrl" | "rightcontrol" | "right_ctrl" | "right_control" => modifier_bits::CONTROL,
        "capslock" | "caps_lock" => modifier_bits::ALPHA_SHIFT,
        "fn" | "function" => modifier_bits::SECONDARY_FN,
        _ => modifier_bits::NONE,
    }
}

/// Routes a raw macOS key-down tap observation through [`UserInputMonitor`].
///
/// Events tagged with [`OWN_EVENT_TAG`] are ignored; two untagged Escape presses within
/// the kill switch window flip the kill switch and return [`MonitorOutcome::Killed`].
pub fn process_tap_key_down(
    monitor: &mut UserInputMonitor,
    keycode: u16,
    source_tag: i64,
    now_secs: f64,
) -> MonitorOutcome {
    monitor.handle("key_down", Some(keycode), source_tag, now_secs)
}

// ---------------------------------------------------------------------------
// Live macOS CoreGraphics implementation (macOS only)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod live {
    use super::*;
    use crate::skydive::input::{InputBackend, KillSwitch, OsEvent};
    use core_foundation::runloop::{kCFRunLoopCommonModes, CFRunLoop};
    use core_graphics::event::{
        CGEvent, CGEventFlags, CGEventTap, CGEventTapLocation, CGEventTapOptions,
        CGEventTapPlacement, CGEventType, CGMouseButton, EventField, ScrollEventUnit,
    };
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
    use core_graphics::geometry::CGPoint;
    use core_graphics::sys::CGEventSourceRef;
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceSetUserData(source: CGEventSourceRef, user_data: i64);
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    /// Returns `true` if the current process has macOS Accessibility permission enabled.
    pub fn is_accessibility_trusted() -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    fn cg_mouse_button(button: MouseButton) -> CGMouseButton {
        match button {
            MouseButton::Left => CGMouseButton::Left,
            MouseButton::Right => CGMouseButton::Right,
            MouseButton::Middle => CGMouseButton::Center,
        }
    }

    fn cg_mouse_event_type(kind: MouseEventKind) -> CGEventType {
        match kind {
            MouseEventKind::LeftDown => CGEventType::LeftMouseDown,
            MouseEventKind::LeftUp => CGEventType::LeftMouseUp,
            MouseEventKind::RightDown => CGEventType::RightMouseDown,
            MouseEventKind::RightUp => CGEventType::RightMouseUp,
            MouseEventKind::OtherDown => CGEventType::OtherMouseDown,
            MouseEventKind::OtherUp => CGEventType::OtherMouseUp,
        }
    }

    /// Live macOS input backend backed by CoreGraphics `CGEvent` posting.
    ///
    /// Every synthetic event sets `CGEventSource` `userData` (and `EVENT_SOURCE_USER_DATA`)
    /// to the event's tag (defaulting to [`OWN_EVENT_TAG`]) so the listen-only monitor can
    /// ignore agent-generated events.
    pub struct MacOsBackend {
        tap_location: CGEventTapLocation,
        active_modifiers: CGEventFlags,
        default_tag: i64,
    }

    impl Default for MacOsBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MacOsBackend {
        /// Creates a live `MacOsBackend` posting to `CGEventTapLocation::HID` with [`OWN_EVENT_TAG`].
        pub fn new() -> Self {
            Self {
                tap_location: CGEventTapLocation::HID,
                active_modifiers: CGEventFlags::CGEventFlagNull,
                default_tag: OWN_EVENT_TAG,
            }
        }

        /// Returns the default `CGEventSource` user-data tag used by this backend.
        pub fn default_tag(&self) -> i64 {
            self.default_tag
        }

        /// Convenience helper that performs a full mouse click (`MouseDown` + `MouseUp`)
        /// for `Left`, `Right`, or `Middle` button at `(x, y)`.
        pub fn click(
            &mut self,
            x: f64,
            y: f64,
            button: MouseButton,
            click_state: u32,
        ) -> Result<(), String> {
            let tag = self.default_tag;
            self.post(&OsEvent::MouseDown {
                x,
                y,
                button,
                click_state,
                tag,
            })?;
            self.post(&OsEvent::MouseUp {
                x,
                y,
                button,
                click_state,
                tag,
            })
        }

        fn make_source(&self, tag: i64) -> Result<CGEventSource, String> {
            let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState)
                .map_err(|()| "failed to create CGEventSource".to_string())?;
            unsafe {
                // `CGEventSource` wraps a `CGEventSourceRef` pointer as its first/only field
                // via `foreign_type!`; read the raw pointer to stamp `userData`.
                let ptr = *(std::ptr::from_ref(&source) as *const CGEventSourceRef);
                CGEventSourceSetUserData(ptr, tag);
            }
            Ok(source)
        }

        fn stamp_and_post(&self, event: &CGEvent, tag: i64) {
            event.set_integer_value_field(EventField::EVENT_SOURCE_USER_DATA, tag);
            event.post(self.tap_location);
        }

        fn post_mouse_button(
            &self,
            x: f64,
            y: f64,
            is_down: bool,
            button: MouseButton,
            click_state: u32,
            tag: i64,
        ) -> Result<(), String> {
            let spec = mouse_event_spec(is_down, button, click_state);
            let source = self.make_source(tag)?;
            let event = CGEvent::new_mouse_event(
                source,
                cg_mouse_event_type(spec.kind),
                CGPoint::new(x, y),
                cg_mouse_button(spec.button),
            )
            .map_err(|()| "failed to create CGEvent mouse button event".to_string())?;
            event.set_integer_value_field(EventField::MOUSE_EVENT_CLICK_STATE, spec.click_state);
            if !self.active_modifiers.is_empty() {
                event.set_flags(self.active_modifiers);
            }
            self.stamp_and_post(&event, tag);
            Ok(())
        }
    }

    impl InputBackend for MacOsBackend {
        fn name(&self) -> &'static str {
            "macos-cg"
        }

        fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
            match ev {
                OsEvent::MouseMove { x, y, tag } => {
                    let source = self.make_source(*tag)?;
                    let event = CGEvent::new_mouse_event(
                        source,
                        CGEventType::MouseMoved,
                        CGPoint::new(*x, *y),
                        CGMouseButton::Left,
                    )
                    .map_err(|()| "failed to create CGEvent mouse move".to_string())?;
                    if !self.active_modifiers.is_empty() {
                        event.set_flags(self.active_modifiers);
                    }
                    self.stamp_and_post(&event, *tag);
                    Ok(())
                }
                OsEvent::MouseDown {
                    x,
                    y,
                    button,
                    click_state,
                    tag,
                } => self.post_mouse_button(*x, *y, true, *button, *click_state, *tag),
                OsEvent::MouseUp {
                    x,
                    y,
                    button,
                    click_state,
                    tag,
                } => self.post_mouse_button(*x, *y, false, *button, *click_state, *tag),
                OsEvent::Scroll { dx, dy, tag } => {
                    let (wheel1, wheel2) = scroll_wheel_deltas(*dx, *dy);
                    let source = self.make_source(*tag)?;
                    let event = CGEvent::new_scroll_event(
                        source,
                        ScrollEventUnit::LINE,
                        2,
                        wheel1,
                        wheel2,
                        0,
                    )
                    .map_err(|()| "failed to create CGEvent scroll event".to_string())?;
                    self.stamp_and_post(&event, *tag);
                    Ok(())
                }
                OsEvent::KeyDown { key, tag } => {
                    let keycode = key_name_to_macos_keycode(key)
                        .ok_or_else(|| format!("unknown macOS key name: '{key}'"))?;
                    let mod_bits = modifier_flag_bits(key);
                    if mod_bits != 0 {
                        self.active_modifiers |= CGEventFlags::from_bits_truncate(mod_bits);
                    }
                    let source = self.make_source(*tag)?;
                    let event = CGEvent::new_keyboard_event(source, keycode, true)
                        .map_err(|()| format!("failed to create CGEvent key down for '{key}'"))?;
                    event.set_flags(self.active_modifiers);
                    self.stamp_and_post(&event, *tag);
                    Ok(())
                }
                OsEvent::KeyUp { key, tag } => {
                    let keycode = key_name_to_macos_keycode(key)
                        .ok_or_else(|| format!("unknown macOS key name: '{key}'"))?;
                    let mod_bits = modifier_flag_bits(key);
                    if mod_bits != 0 {
                        self.active_modifiers
                            .remove(CGEventFlags::from_bits_truncate(mod_bits));
                    }
                    let source = self.make_source(*tag)?;
                    let event = CGEvent::new_keyboard_event(source, keycode, false)
                        .map_err(|()| format!("failed to create CGEvent key up for '{key}'"))?;
                    event.set_flags(self.active_modifiers);
                    self.stamp_and_post(&event, *tag);
                    Ok(())
                }
                OsEvent::Unicode { text, tag } => {
                    for chunk in split_utf16_chunks(text, MAX_UNICODE_CHUNK_UTF16) {
                        let source_down = self.make_source(*tag)?;
                        let down =
                            CGEvent::new_keyboard_event(source_down, 0, true).map_err(|()| {
                                "failed to create CGEvent unicode key down".to_string()
                            })?;
                        down.set_string_from_utf16_unchecked(&chunk);
                        self.stamp_and_post(&down, *tag);

                        let source_up = self.make_source(*tag)?;
                        let up = CGEvent::new_keyboard_event(source_up, 0, false)
                            .map_err(|()| "failed to create CGEvent unicode key up".to_string())?;
                        up.set_string_from_utf16_unchecked(&chunk);
                        self.stamp_and_post(&up, *tag);
                    }
                    Ok(())
                }
                OsEvent::Sleep { ms } => {
                    if *ms > 0 {
                        thread::sleep(Duration::from_millis(*ms));
                    }
                    Ok(())
                }
            }
        }
    }

    /// Global listen-only macOS `CGEventTap` monitor that flips [`KillSwitch`] when the user
    /// presses Escape twice within the configured window (ignoring agent events tagged with
    /// [`OWN_EVENT_TAG`]).
    ///
    /// Dropping the monitor stops the background `CFRunLoop` and joins the listener thread.
    pub struct EscapeKillSwitchMonitor {
        run_loop: Option<CFRunLoop>,
        thread: Option<JoinHandle<()>>,
    }

    impl EscapeKillSwitchMonitor {
        /// Starts the global Escape key monitor on a background thread.
        ///
        /// Fails with an explanatory error if macOS Accessibility / Input Monitoring
        /// permissions have not been granted to the host process.
        pub fn start(killswitch: KillSwitch) -> Result<Self, String> {
            let (tx, rx) = mpsc::sync_channel::<Result<CFRunLoop, String>>(1);

            let handle = thread::Builder::new()
                .name("skydive-esc-killswitch".to_string())
                .spawn(move || {
                    let start = Instant::now();
                    let takeover_switch = killswitch.clone();
                    let monitor = Mutex::new(UserInputMonitor::new(killswitch));

                    let tap_result = CGEventTap::new(
                        CGEventTapLocation::HID,
                        CGEventTapPlacement::HeadInsertEventTap,
                        CGEventTapOptions::ListenOnly,
                        vec![CGEventType::KeyDown],
                        move |_proxy, etype, event| {
                            if matches!(etype, CGEventType::KeyDown) {
                                let source_tag = event
                                    .get_integer_value_field(EventField::EVENT_SOURCE_USER_DATA);
                                let keycode = event
                                    .get_integer_value_field(EventField::KEYBOARD_EVENT_KEYCODE)
                                    as u16;
                                let now_secs = start.elapsed().as_secs_f64();
                                let mut guard =
                                    monitor.lock().unwrap_or_else(|e| e.into_inner());
                                let outcome = process_tap_key_down(
                                    &mut guard,
                                    keycode,
                                    source_tag,
                                    now_secs,
                                );
                                // Human takeover: any untagged human key
                                // press pauses/cancels execution until an
                                // operator reset. Agent-tagged events are
                                // ignored by the monitor.
                                if outcome == MonitorOutcome::HumanTakeover {
                                    takeover_switch.trigger("human input takeover");
                                }
                            }
                            None
                        },
                    );

                    let tap = match tap_result {
                        Ok(t) => t,
                        Err(()) => {
                            let _ = tx.send(Err(
                                "failed to create macOS CGEventTap; grant Accessibility / Input Monitoring permissions in System Settings -> Privacy & Security"
                                    .to_string(),
                            ));
                            return;
                        }
                    };

                    let loop_source = match tap.mach_port.create_runloop_source(0) {
                        Ok(src) => src,
                        Err(()) => {
                            let _ = tx.send(Err(
                                "failed to create CFRunLoopSource for CGEventTap".to_string(),
                            ));
                            return;
                        }
                    };

                    let current_loop = CFRunLoop::get_current();
                    unsafe {
                        current_loop.add_source(&loop_source, kCFRunLoopCommonModes);
                    }
                    tap.enable();

                    if tx.send(Ok(current_loop)).is_err() {
                        return;
                    }

                    CFRunLoop::run_current();
                })
                .map_err(|e| format!("failed to spawn Escape monitor thread: {e}"))?;

            let run_loop = rx
                .recv()
                .map_err(|_| "Escape monitor thread exited before initializing".to_string())??;

            Ok(Self {
                run_loop: Some(run_loop),
                thread: Some(handle),
            })
        }

        /// Stops the background `CFRunLoop` and joins the monitor thread.
        pub fn stop(&mut self) {
            if let Some(rl) = self.run_loop.take() {
                rl.stop();
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    impl Drop for EscapeKillSwitchMonitor {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(target_os = "macos")]
#[allow(unused_imports)]
pub use live::{is_accessibility_trusted, EscapeKillSwitchMonitor, MacOsBackend};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skydive::input::{KillSwitch, MACOS_ESC_KEYCODE};

    #[test]
    fn own_event_tag_matches_our_tag() {
        assert_eq!(OWN_EVENT_TAG, OUR_TAG);
        assert_eq!(OWN_EVENT_TAG, 0x05C7_D1FE);
    }

    #[test]
    fn keycode_mapping_covers_letters_digits_modifiers_and_navigation() {
        assert_eq!(key_name_to_macos_keycode("a"), Some(0x00));
        assert_eq!(key_name_to_macos_keycode("A"), Some(0x00));
        assert_eq!(key_name_to_macos_keycode("  Return "), Some(0x24));
        assert_eq!(key_name_to_macos_keycode("enter"), Some(0x24));
        assert_eq!(key_name_to_macos_keycode("esc"), Some(MACOS_ESC_KEYCODE));
        assert_eq!(key_name_to_macos_keycode("escape"), Some(MACOS_ESC_KEYCODE));
        assert_eq!(key_name_to_macos_keycode("cmd"), Some(0x37));
        assert_eq!(key_name_to_macos_keycode("shift"), Some(0x38));
        assert_eq!(key_name_to_macos_keycode("option"), Some(0x3A));
        assert_eq!(key_name_to_macos_keycode("ctrl"), Some(0x3B));
        assert_eq!(key_name_to_macos_keycode("space"), Some(0x31));
        assert_eq!(key_name_to_macos_keycode("f12"), Some(0x6F));
        assert_eq!(key_name_to_macos_keycode("left"), Some(0x7B));
        assert_eq!(key_name_to_macos_keycode("up"), Some(0x7E));
        assert_eq!(key_name_to_macos_keycode("nonexistent_key"), None);
    }

    #[test]
    fn modifier_flag_bits_returns_expected_masks() {
        assert_eq!(modifier_flag_bits("cmd"), modifier_bits::COMMAND);
        assert_eq!(modifier_flag_bits("RightShift"), modifier_bits::SHIFT);
        assert_eq!(modifier_flag_bits("alt"), modifier_bits::ALTERNATE);
        assert_eq!(modifier_flag_bits("control"), modifier_bits::CONTROL);
        assert_eq!(modifier_flag_bits("capslock"), modifier_bits::ALPHA_SHIFT);
        assert_eq!(modifier_flag_bits("fn"), modifier_bits::SECONDARY_FN);
        assert_eq!(modifier_flag_bits("a"), modifier_bits::NONE);
        assert_eq!(modifier_flag_bits("escape"), modifier_bits::NONE);
    }

    #[test]
    fn mouse_event_spec_maps_buttons_and_clamps_click_state() {
        assert_eq!(
            mouse_event_spec(true, MouseButton::Left, 0),
            MouseEventSpec {
                kind: MouseEventKind::LeftDown,
                button: MouseButton::Left,
                click_state: 1,
            }
        );
        assert_eq!(
            mouse_event_spec(false, MouseButton::Left, 2),
            MouseEventSpec {
                kind: MouseEventKind::LeftUp,
                button: MouseButton::Left,
                click_state: 2,
            }
        );
        assert_eq!(
            mouse_event_spec(true, MouseButton::Right, 1),
            MouseEventSpec {
                kind: MouseEventKind::RightDown,
                button: MouseButton::Right,
                click_state: 1,
            }
        );
        assert_eq!(
            mouse_event_spec(false, MouseButton::Right, 1),
            MouseEventSpec {
                kind: MouseEventKind::RightUp,
                button: MouseButton::Right,
                click_state: 1,
            }
        );
        assert_eq!(
            mouse_event_spec(true, MouseButton::Middle, 1),
            MouseEventSpec {
                kind: MouseEventKind::OtherDown,
                button: MouseButton::Middle,
                click_state: 1,
            }
        );
    }

    #[test]
    fn scroll_wheel_deltas_maps_vertical_first_then_horizontal() {
        assert_eq!(scroll_wheel_deltas(-3, 5), (5, -3));
        assert_eq!(scroll_wheel_deltas(0, -10), (-10, 0));
    }

    #[test]
    fn split_utf16_chunks_preserves_surrogate_pairs_and_bounds() {
        assert!(split_utf16_chunks("", MAX_UNICODE_CHUNK_UTF16).is_empty());

        let ascii = "abcdefghijklmnopqrstuvwxyz"; // 26 UTF-16 units
        let chunks = split_utf16_chunks(ascii, MAX_UNICODE_CHUNK_UTF16);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 20);
        assert_eq!(chunks[1].len(), 6);

        // Emoji (😀 = 2 UTF-16 code units) placed right at a boundary must not split
        let boundary = "abc😀def";
        let small = split_utf16_chunks(boundary, 4);
        assert_eq!(small.len(), 3);
        let reconstructed: String = small
            .iter()
            .map(|c| String::from_utf16(c).expect("valid UTF-16 chunk"))
            .collect();
        assert_eq!(reconstructed, boundary);
    }

    #[test]
    fn process_tap_key_down_ignores_own_tag_and_kills_on_double_escape() {
        let ks = KillSwitch::new(1.0);
        let mut monitor = UserInputMonitor::new(ks.clone());

        // Agent's own Escape events are ignored
        assert_eq!(
            process_tap_key_down(&mut monitor, MACOS_ESC_KEYCODE, OWN_EVENT_TAG, 1.0),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert_eq!(
            process_tap_key_down(&mut monitor, MACOS_ESC_KEYCODE, OWN_EVENT_TAG, 1.2),
            MonitorOutcome::IgnoredAgentEvent
        );
        assert!(!ks.is_stopped());

        // Real user Escape x2 flips KillSwitch
        assert_eq!(
            process_tap_key_down(&mut monitor, MACOS_ESC_KEYCODE, 0, 2.0),
            MonitorOutcome::HumanTakeover
        );
        assert!(!ks.is_stopped());
        assert_eq!(
            process_tap_key_down(&mut monitor, MACOS_ESC_KEYCODE, 0, 2.4),
            MonitorOutcome::Killed
        );
        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("Esc pressed twice"));
    }
}
