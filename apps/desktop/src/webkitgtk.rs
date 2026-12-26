//! Workarounds for `WebKitGTK` bugs on Linux.

use tauri::{Config, utils::config::WebviewUrl};

pub(crate) const DMABUF_RENDERER_SWITCH: &str = "WEBKIT_DISABLE_DMABUF_RENDERER";
/// With both compilers off, the pages' `WebAssembly` is interpreted. Compiled by `WebKitGTK` 2.50.4,
/// about one load in 700 ran a loop once too often or read out of bounds, which froze the page;
/// interpreted, none of 5,800 did. Other Rust apps hit the same bug (storytold/pdfcraft#9467). No
/// later version is known to be free of it, and the pages are no slower interpreted.
pub(crate) const COMPILER_SWITCHES: [&str; 2] = ["JSC_useBBQJIT", "JSC_useOMGJIT"];
#[cfg(target_os = "linux")]
const COMPOSITING_SWITCH: &str = "WEBKIT_DISABLE_COMPOSITING_MODE";

/// NVIDIA's GBM rejects the buffers the DMA-BUF renderer allocates ("Failed to create GBM buffer
/// ... Invalid argument" in 2.52 and 2.54), which leaves every window blank. NVIDIA renders the
/// windows when its GPU is the boot GPU, which Mesa and the compositors default to, or when PRIME
/// render offload sent the app to it.
#[cfg(target_os = "linux")]
pub(crate) fn nvidia_renders_windows() -> bool {
    use std::{ffi::OsStr, fs};

    if std::env::var_os("__NV_PRIME_RENDER_OFFLOAD").is_some_and(|value| value == "1") {
        return true;
    }
    let Ok(devices) = fs::read_dir("/sys/bus/pci/devices") else {
        return false;
    };
    devices
        .flatten()
        .map(|device| device.path())
        .find(|device| {
            fs::read_to_string(device.join("boot_vga")).is_ok_and(|value| value.trim() == "1")
        })
        .and_then(|boot_gpu| fs::read_link(boot_gpu.join("driver")).ok())
        .is_some_and(|driver| driver.file_name() == Some(OsStr::new("nvidia")))
}

#[cfg(not(target_os = "linux"))]
pub(crate) const fn nvidia_renders_windows() -> bool {
    false
}

/// Without the DMA-BUF renderer or compositing, `WebKitGTK` 2.54 clears the whole surface and
/// repaints only what changed, so a transparent window keeps only its last repaint. The bug
/// (bugs.webkit.org 324543) is fixed in 324966@main but not in 2.54.3; 2.53 is the 2.54
/// development series.
#[cfg(target_os = "linux")]
pub(crate) fn wipes_transparent_windows() -> bool {
    let switched_off = |name| std::env::var_os(name).is_some_and(|value| value != "0");
    // SAFETY: the version getters take no arguments and return constants built into the library.
    #[expect(unsafe_code, reason = "FFI")]
    let (major, minor) = unsafe {
        (
            webkit2gtk_sys::webkit_get_major_version(),
            webkit2gtk_sys::webkit_get_minor_version(),
        )
    };
    major == 2
        && (53..=54).contains(&minor)
        && (switched_off(DMABUF_RENDERER_SWITCH) || switched_off(COMPOSITING_SWITCH))
}

#[cfg(not(target_os = "linux"))]
pub(crate) const fn wipes_transparent_windows() -> bool {
    false
}

/// Each page reads `opaque` from its URL and switches to a look without see-through pixels.
pub(crate) fn make_transparent_windows_opaque(config: &mut Config) {
    for window in config
        .app
        .windows
        .iter_mut()
        .filter(|window| window.transparent)
    {
        window.transparent = false;
        if let WebviewUrl::App(path) = &mut window.url {
            path.as_mut_os_string().push("&opaque");
        }
    }
}
