//! Pen side buttons on Windows. winit reports a pen as touches and drops its buttons, so
//! the barrel button never reaches egui; this reads it from the pen's own messages
//! (a hook on the event loop, before winit handles them). The views treat a held barrel
//! button like the middle mouse button: dragging pans.
//!
//! The same hook tells the numeric keypad from the other keys (see [`from_numpad`]).
//!
//! `MP_PEN_LOG=1` writes what the pen and the middle mouse button send to
//! `material-painter-pen.log` in the temp folder, for tablet drivers that act up.

use eframe::egui::Key;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static BARREL: AtomicBool = AtomicBool::new(false);
/// A bit per key in [`PAD`]: its last press came from the numeric keypad.
static NUMPAD: AtomicU32 = AtomicU32::new(0);

/// The keys the keypad shares with the rest of the keyboard, each with its keypad and main
/// keyboard scan codes. egui gives both the same `Key`, and Blender's views need them apart.
const PAD: [(Key, u32, u32); 13] = [
    (Key::Num0, 0x52, 0x0b),
    (Key::Num1, 0x4f, 0x02),
    (Key::Num2, 0x50, 0x03),
    (Key::Num3, 0x51, 0x04),
    (Key::Num4, 0x4b, 0x05),
    (Key::Num5, 0x4c, 0x06),
    (Key::Num6, 0x4d, 0x07),
    (Key::Num7, 0x47, 0x08),
    (Key::Num8, 0x48, 0x09),
    (Key::Num9, 0x49, 0x0a),
    (Key::Period, 0x53, 0x34),
    (Key::Plus, 0x4e, 0x0d),
    (Key::Minus, 0x4a, 0x0c),
];

/// The last press of this key came from the numeric keypad (always false off Windows).
pub fn from_numpad(key: Key) -> bool {
    PAD.iter().position(|k| k.0 == key).is_some_and(|k| NUMPAD.load(Ordering::Relaxed) & (1 << k) != 0)
}

/// Notes a key press by its scan code. The keypad's codes are not "extended"; the arrows,
/// Home and the rest that share them are.
#[cfg(any(windows, test))]
fn note_key(scan: u32, extended: bool) {
    if extended {
        return;
    }
    for (k, (_, pad, main)) in PAD.iter().enumerate() {
        if scan == *pad {
            NUMPAD.fetch_or(1 << k, Ordering::Relaxed);
        } else if scan == *main {
            NUMPAD.fetch_and(!(1 << k), Ordering::Relaxed);
        }
    }
}

/// Presses a key as the keypad or the main keyboard would (offscreen tests).
#[cfg(test)]
pub fn test_note_key(key: Key, numpad: bool) {
    if let Some((_, pad, main)) = PAD.iter().find(|k| k.0 == key) {
        note_key(if numpad { *pad } else { *main }, false);
    }
}

/// The pen's barrel (side) button is held.
pub fn barrel_down() -> bool {
    BARREL.load(Ordering::Relaxed)
}

/// Watches the pen's messages on the app's event loop (Windows only).
pub fn install(options: &mut eframe::NativeOptions) {
    #[cfg(windows)]
    {
        options.event_loop_builder = Some(Box::new(|builder| {
            use winit::platform::windows::EventLoopBuilderExtWindows;
            let mut log = std::env::var_os("MP_PEN_LOG").is_some().then(win::Log::open).flatten();
            builder.with_msg_hook(move |msg| {
                // SAFETY: winit hands the hook the `MSG` it just took off the queue.
                let msg = unsafe { &*(msg as *const windows_sys::Win32::UI::WindowsAndMessaging::MSG) };
                win::message(msg, log.as_mut());
                false
            });
        }));
    }
    #[cfg(not(windows))]
    let _ = options;
}

#[cfg(windows)]
mod win {
    use super::{BARREL, note_key};
    use std::io::Write;
    use std::sync::atomic::Ordering;
    use windows_sys::Win32::UI::Input::Pointer::{GetPointerPenInfo, GetPointerType, POINTER_PEN_INFO};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        MSG, PEN_FLAG_BARREL, PT_PEN, WM_KEYDOWN, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_POINTERDOWN, WM_POINTERUP, WM_POINTERUPDATE, WM_SYSKEYDOWN,
    };

    pub struct Log {
        file: std::fs::File,
        last: Option<(u32, u32)>,
    }

    impl Log {
        pub fn open() -> Option<Log> {
            let path = std::env::temp_dir().join("material-painter-pen.log");
            std::fs::File::create(path).ok().map(|file| Log { file, last: None })
        }
    }

    pub fn message(msg: &MSG, log: Option<&mut Log>) {
        match msg.message {
            WM_KEYDOWN | WM_SYSKEYDOWN => note_key((msg.lParam >> 16) as u32 & 0xff, msg.lParam & (1 << 24) != 0),
            WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP => {
                let id = (msg.wParam & 0xffff) as u32;
                let mut kind = 0;
                // SAFETY: plain queries about the pointer this message is for.
                if unsafe { GetPointerType(id, &mut kind) } == 0 || kind != PT_PEN {
                    return;
                }
                let mut info: POINTER_PEN_INFO = unsafe { std::mem::zeroed() };
                if unsafe { GetPointerPenInfo(id, &mut info) } == 0 {
                    return;
                }
                BARREL.store(info.penFlags & PEN_FLAG_BARREL != 0, Ordering::Relaxed);
                if let Some(log) = log {
                    // Only changes: hovering sends a stream of identical updates.
                    let now = (info.penFlags, info.pointerInfo.pointerFlags);
                    if log.last != Some(now) {
                        log.last = Some(now);
                        let _ = writeln!(log.file, "pen: penFlags {:#x}, pointerFlags {:#x}", now.0, now.1);
                    }
                }
            }
            WM_MBUTTONDOWN | WM_MBUTTONUP => {
                if let Some(log) = log {
                    let what = if msg.message == WM_MBUTTONDOWN { "down" } else { "up" };
                    let _ = writeln!(log.file, "middle mouse button {what}");
                }
            }
            _ => {}
        }
    }
}
