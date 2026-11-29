//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first constrains it (its
//! constrained-change routines run), then suspends it (its suspend routines
//! run, and it has a second to save) and then ends the process. Closing the
//! title's window does the same here; a new launch then starts `victory`
//! again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

/// A suspend routine (`quiesced`) or a constrained-change routine
/// (`constrained`): both take a flag and the title's context.
type Routine = extern "system" fn(flag: u8, context: *mut c_void);

/// Registration id, routine and context.
type Registration = (usize, Routine, usize);

/// Each suspend routine.
static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Each constrained-change routine.
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

/// Adds `routine` to `list` and writes its registration id.
fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The host's own version never calls the routine (a desktop app is never
/// constrained), so a title waiting for it would never suspend.
pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("victory.wndproc");

const MONITOR_DEFAULTTOPRIMARY: u32 = 1;
const MONITOR_DEFAULTTONEAREST: u32 = 2;

/// Minimum window dimensions treated as a title render window for borderless
/// fullscreen (skips tiny hidden/message/test helper windows).
const MIN_BORDERLESS_WIDTH: i32 = 320;
const MIN_BORDERLESS_HEIGHT: i32 = 200;

/// Border/caption styles stripped when switching a top-level window to
/// borderless fullscreen (`WS_POPUP | WS_VISIBLE`).
const BORDERLESS_STRIP_STYLE: u32 = wm::WS_OVERLAPPEDWINDOW | wm::WS_BORDER | wm::WS_DLGFRAME;

/// Extended frame/topmost styles stripped for borderless fullscreen so
/// Windows 11 Independent Flip engages and Alt+Tab remains responsive.
const BORDERLESS_STRIP_EX_STYLE: u32 = wm::WS_EX_DLGMODALFRAME
    | wm::WS_EX_CLIENTEDGE
    | wm::WS_EX_STATICEDGE
    | wm::WS_EX_WINDOWEDGE
    | wm::WS_EX_TOPMOST;

#[repr(C)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: RECT,
    rc_work: RECT,
    dw_flags: u32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn MonitorFromWindow(hwnd: HWND, dw_flags: u32) -> isize;
    fn GetMonitorInfoW(hmonitor: isize, lpmi: *mut MonitorInfo) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BorderlessMode {
    Disabled,
    Forced,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WindowPlacement {
    ex_style: u32,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    borderless: bool,
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let p = place_window(parent, ex_style, style, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (with borderless/fit applied).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            p.ex_style, class, name, p.style, p.x, p.y, p.width, p.height, parent, menu, instance,
            param,
        )
    };
    hook(hwnd);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let p = place_window(parent, ex_style, style, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (with borderless/fit applied).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            p.ex_style, class, name, p.style, p.x, p.y, p.width, p.height, parent, menu, instance,
            param,
        )
    };
    hook(hwnd);
    hwnd
}

fn parse_borderless(value: Option<&str>) -> BorderlessMode {
    match value.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            BorderlessMode::Disabled
        }
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            BorderlessMode::Forced
        }
        _ => BorderlessMode::Auto,
    }
}

fn borderless_mode() -> BorderlessMode {
    static MODE: std::sync::OnceLock<BorderlessMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let val = std::env::var("VICTORY_BORDERLESS").ok();
        parse_borderless(val.as_deref())
    })
}

fn fsr_1440p_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_FSR_1440P")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1")
    })
}

fn query_monitor_rects(hwnd: HWND) -> Option<(RECT, RECT)> {
    let flags = if hwnd.is_null() {
        MONITOR_DEFAULTTOPRIMARY
    } else {
        MONITOR_DEFAULTTONEAREST
    };
    let mut info = MonitorInfo {
        cb_size: std::mem::size_of::<MonitorInfo>() as u32,
        rc_monitor: RECT::default(),
        rc_work: RECT::default(),
        dw_flags: 0,
    };
    // SAFETY: `MonitorFromWindow` accepts NULL with `MONITOR_DEFAULTTOPRIMARY`;
    // `info.cb_size` is initialized to the exact struct size.
    unsafe {
        let hmon = MonitorFromWindow(hwnd, flags);
        if hmon != 0 && GetMonitorInfoW(hmon, &mut info) != 0 {
            return Some((info.rc_monitor, info.rc_work));
        }
    }
    let mut work = RECT::default();
    // SAFETY: fallback to the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut work).cast(), 0) };
    (known != 0).then_some((work, work))
}

fn should_use_borderless(
    width: i32,
    height: i32,
    monitor: &RECT,
    limit: Option<(i32, i32)>,
    mode: BorderlessMode,
    fsr_1440p: bool,
) -> bool {
    if mode == BorderlessMode::Disabled {
        return false;
    }
    let mon_w = monitor.right - monitor.left;
    let mon_h = monitor.bottom - monitor.top;
    if width < MIN_BORDERLESS_WIDTH || height < MIN_BORDERLESS_HEIGHT || mon_w <= 0 || mon_h <= 0 {
        return false;
    }
    match mode {
        BorderlessMode::Disabled => false,
        BorderlessMode::Forced => true,
        BorderlessMode::Auto => {
            let (desired_w, desired_h) = match limit {
                Some((lw, lh)) => (width.min(lw), height.min(lh)),
                None => (width, height),
            };
            let fills_monitor = desired_w >= mon_w && desired_h >= mon_h;
            let fsr_unrestricted =
                fsr_1440p && limit.is_none_or(|(lw, lh)| lw >= mon_w && lh >= mon_h);
            fills_monitor || fsr_unrestricted
        }
    }
}

fn resolve_window_placement(
    ex_style: u32,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    monitor: &RECT,
    work_area: &RECT,
    limit: Option<(i32, i32)>,
    mode: BorderlessMode,
    fsr_1440p: bool,
) -> WindowPlacement {
    if should_use_borderless(width, height, monitor, limit, mode, fsr_1440p) {
        let mon_w = monitor.right - monitor.left;
        let mon_h = monitor.bottom - monitor.top;
        return WindowPlacement {
            ex_style: ex_style & !BORDERLESS_STRIP_EX_STYLE,
            style: (style & !BORDERLESS_STRIP_STYLE) | wm::WS_POPUP | wm::WS_VISIBLE,
            x: monitor.left,
            y: monitor.top,
            width: mon_w,
            height: mon_h,
            borderless: true,
        };
    }
    let fitted = fit_with_limit(work_area, width, height, limit);
    if fitted == (width, height) {
        return WindowPlacement {
            ex_style,
            style,
            x,
            y,
            width,
            height,
            borderless: false,
        };
    }
    let (w, h) = fitted;
    let left = work_area.left + (work_area.right - work_area.left - w) / 2;
    let top = work_area.top + (work_area.bottom - work_area.top - h) / 2;
    WindowPlacement {
        ex_style,
        style,
        x: left,
        y: top,
        width: w,
        height: h,
        borderless: false,
    }
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// When borderless is active (`VICTORY_BORDERLESS=1`, or by default when
/// desired dimensions fill the native monitor / `VICTORY_FSR_1440P=1`), a
/// top-level window is promoted to `WS_POPUP | WS_VISIBLE` covering the full
/// monitor rect so Windows 11 Independent Flip, VRR and tearing engage.
/// Otherwise (`VICTORY_BORDERLESS=0` or smaller `VICTORY_WINDOW_MAX`), an
/// oversized window is shrunk to fit the work area, keeping its proportions,
/// and centred.
fn place_window(
    parent: HWND,
    ex_style: u32,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> WindowPlacement {
    if !parent.is_null() {
        return WindowPlacement {
            ex_style,
            style,
            x,
            y,
            width,
            height,
            borderless: false,
        };
    }
    let Some((monitor, work_area)) = query_monitor_rects(std::ptr::null_mut()) else {
        return WindowPlacement {
            ex_style,
            style,
            x,
            y,
            width,
            height,
            borderless: false,
        };
    };
    let limit = window_limit();
    let mode = borderless_mode();
    let fsr = fsr_1440p_enabled();
    let placed = resolve_window_placement(
        ex_style, style, x, y, width, height, &monitor, &work_area, limit, mode, fsr,
    );
    if placed.borderless {
        tracing::info!(
            width,
            height,
            to = ?(placed.width, placed.height),
            origin = ?(placed.x, placed.y),
            ?mode,
            fsr_1440p = fsr,
            ?limit,
            "title window promoted to borderless fullscreen"
        );
    } else if (placed.width, placed.height) != (width, height) {
        tracing::info!(
            width,
            height,
            to = ?(placed.width, placed.height),
            ?limit,
            "title window fitted to the screen"
        );
    }
    placed
}

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (width, height) = value.trim().split_once(['x', 'X'])?;
    let (width, height) = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn window_limit() -> Option<(i32, i32)> {
    static LIMIT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let value = std::env::var_os("VICTORY_WINDOW_MAX")?;
        let parsed = value.to_str().and_then(parse_window_limit);
        if parsed.is_none() {
            tracing::warn!(
                ?value,
                "ignoring invalid VICTORY_WINDOW_MAX; expected positive WIDTHxHEIGHT"
            );
        }
        parsed
    })
}

fn fit_with_limit(
    area: &RECT,
    width: i32,
    height: i32,
    limit: Option<(i32, i32)>,
) -> (i32, i32) {
    let Some((max_width, max_height)) = limit else {
        return fit_into(area, width, height);
    };
    let bounded = RECT {
        left: 0,
        top: 0,
        right: (area.right - area.left).min(max_width),
        bottom: (area.bottom - area.top).min(max_height),
    };
    fit_into(&bounded, width, height)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let constrain = constrained().clone();
    let suspend = routines().clone();
    tracing::info!(
        constrained = constrain.len(),
        routines = suspend.len(),
        "{why}: suspending the title"
    );
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        constrain_then_suspend(&constrain, &suspend);
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Runs the constrained-change routines (constrained), then the suspend
/// routines (quiesced), as the console does when it suspends a title.
/// Some titles' suspend routines wait for a state that only their
/// constrained routine brings about; called alone they never return.
fn constrain_then_suspend(constrain: &[Registration], suspend: &[Registration]) {
    for &(_, routine, context) in constrain.iter().chain(suspend) {
        routine(1, context as *mut c_void);
    }
}

/// Set in the environment of a relaunched `victory`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "VICTORY_RELAUNCHED_FROM";

/// Starts `victory` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `victory`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // Finish any pending async PNG captures and save compiled host pipelines
    // before terminating the process.
    #[cfg(windows)]
    {
        victory_gpu::present::drain_captures();
        victory_gpu::pipeline::save_pipeline_cache();
    }
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn constrained_registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(None, std::ptr::null_mut(), &mut a),
            ERROR_INVALID_PARAMETER
        );
        UnregisterAppConstrainedChangeNotification(a);
        let left: Vec<_> = constrained().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    /// What `recording_routine` saw: (context, flag) per call, in order.
    static CALLS: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());

    extern "system" fn recording_routine(flag: u8, context: *mut c_void) {
        CALLS.lock().unwrap().push((context as usize, flag));
    }

    #[test]
    fn constrained_routines_run_before_suspend_routines() {
        let r: Routine = recording_routine;
        constrain_then_suspend(&[(1, r, 10), (2, r, 11)], &[(3, r, 20), (4, r, 21)]);
        assert_eq!(*CALLS.lock().unwrap(), [(10, 1), (11, 1), (20, 1), (21, 1)]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_fits_4k_into_1080p() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1490,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((1920, 1080))), (1920, 1080));
        assert_eq!(fit_with_limit(&area, 640, 480, Some((1920, 1080))), (640, 480));
        assert_eq!(fit_with_limit(&area, 3840, 2160, None), (2560, 1440));
    }

    #[test]
    fn configured_window_limit_still_respects_the_work_area() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((2560, 1440))), (1848, 1040));
        assert_eq!(
            fit_with_limit(&area, wm::CW_USEDEFAULT, 0, Some((1920, 1080))),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_preserves_non_widescreen_proportions() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        assert_eq!(fit_with_limit(&area, 1600, 1200, Some((1920, 1080))), (1440, 1080));
    }

    #[test]
    fn window_limit_requires_two_positive_dimensions() {
        assert_eq!(parse_window_limit("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_window_limit(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in [
            "",
            "1920",
            "0x1080",
            "1920x0",
            "-1x1080",
            "1920x-1",
            "1920x1080x2",
            "2147483648x1080",
        ] {
            assert_eq!(parse_window_limit(bad), None, "{bad}");
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }

    #[test]
    fn borderless_env_parsing() {
        assert_eq!(parse_borderless(None), BorderlessMode::Auto);
        assert_eq!(parse_borderless(Some("")), BorderlessMode::Auto);
        assert_eq!(parse_borderless(Some("auto")), BorderlessMode::Auto);
        assert_eq!(parse_borderless(Some("1")), BorderlessMode::Forced);
        assert_eq!(parse_borderless(Some(" true ")), BorderlessMode::Forced);
        assert_eq!(parse_borderless(Some("ON")), BorderlessMode::Forced);
        assert_eq!(parse_borderless(Some("0")), BorderlessMode::Disabled);
        assert_eq!(parse_borderless(Some(" false ")), BorderlessMode::Disabled);
        assert_eq!(parse_borderless(Some("off")), BorderlessMode::Disabled);
    }

    #[test]
    fn borderless_placement_covers_full_monitor_and_strips_frame_styles() {
        let monitor = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        let work = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1400,
        };
        let bordered_style = wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE;
        let ex_with_edges = wm::WS_EX_WINDOWEDGE | wm::WS_EX_TOPMOST;

        // Auto mode with 4K Series X render window on 2560x1440 monitor -> borderless full monitor, NOT 2488x1400.
        let p = resolve_window_placement(
            ex_with_edges,
            bordered_style,
            100,
            100,
            3840,
            2160,
            &monitor,
            &work,
            None,
            BorderlessMode::Auto,
            false,
        );
        assert!(p.borderless);
        assert_eq!((p.x, p.y, p.width, p.height), (0, 0, 2560, 1440));
        assert_ne!(p.style & wm::WS_POPUP, 0);
        assert_ne!(p.style & wm::WS_VISIBLE, 0);
        assert_eq!(p.style & wm::WS_OVERLAPPEDWINDOW, 0);
        assert_eq!(p.ex_style & wm::WS_EX_TOPMOST, 0);
        assert_eq!(p.ex_style & wm::WS_EX_WINDOWEDGE, 0);

        // Auto mode with explicit native 2560x1440 limit -> borderless full monitor.
        let p_native = resolve_window_placement(
            0,
            bordered_style,
            0,
            0,
            3840,
            2160,
            &monitor,
            &work,
            Some((2560, 1440)),
            BorderlessMode::Auto,
            false,
        );
        assert!(p_native.borderless);
        assert_eq!((p_native.width, p_native.height), (2560, 1440));

        // Auto mode with VICTORY_FSR_1440P=1 even when title asks for 1920x1080 -> borderless.
        let p_fsr = resolve_window_placement(
            0,
            bordered_style,
            0,
            0,
            1920,
            1080,
            &monitor,
            &work,
            None,
            BorderlessMode::Auto,
            true,
        );
        assert!(p_fsr.borderless);
        assert_eq!((p_fsr.width, p_fsr.height), (2560, 1440));

        // Auto mode with smaller VICTORY_WINDOW_MAX=1920x1080 -> stays bordered 1920x1080 centered.
        let p_windowed = resolve_window_placement(
            0,
            bordered_style,
            0,
            0,
            3840,
            2160,
            &monitor,
            &work,
            Some((1920, 1080)),
            BorderlessMode::Auto,
            false,
        );
        assert!(!p_windowed.borderless);
        assert_eq!((p_windowed.width, p_windowed.height), (1920, 1080));
        assert_eq!(p_windowed.style, bordered_style);

        // VICTORY_BORDERLESS=0 preserves bordered 2488x1400 work-area fit.
        let p_off = resolve_window_placement(
            0,
            bordered_style,
            0,
            0,
            3840,
            2160,
            &monitor,
            &work,
            None,
            BorderlessMode::Disabled,
            true,
        );
        assert!(!p_off.borderless);
        assert_eq!((p_off.width, p_off.height), (2488, 1400));
        assert_eq!(p_off.style, bordered_style);

        // VICTORY_BORDERLESS=1 forces borderless on secondary monitor offset too.
        let mon2 = RECT {
            left: 2560,
            top: 100,
            right: 5120,
            bottom: 1540,
        };
        let p_forced = resolve_window_placement(
            0,
            bordered_style,
            0,
            0,
            1280,
            720,
            &mon2,
            &mon2,
            None,
            BorderlessMode::Forced,
            false,
        );
        assert!(p_forced.borderless);
        assert_eq!((p_forced.x, p_forced.y, p_forced.width, p_forced.height), (2560, 100, 2560, 1440));

        // Tiny helper/test windows (10x10) are never promoted to borderless fullscreen.
        let p_tiny = resolve_window_placement(
            0,
            0,
            0,
            0,
            10,
            10,
            &monitor,
            &work,
            None,
            BorderlessMode::Forced,
            true,
        );
        assert!(!p_tiny.borderless);
        assert_eq!((p_tiny.width, p_tiny.height), (10, 10));
    }
}
