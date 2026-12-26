//! Opens a local directory, a web page or a system settings page with the desktop's opener.

#[cfg(target_os = "linux")]
use std::ffi::OsString;
use std::{
    ffi::OsStr,
    io,
    path::Path,
    process::{Command, Stdio},
};

use whispernow_domain::ipc::PermissionKind;

const OPENER: &str = if cfg!(target_os = "macos") {
    "open"
} else if cfg!(target_os = "windows") {
    "explorer"
} else {
    "xdg-open"
};

pub fn open_directory(directory: &Path) -> io::Result<()> {
    spawn_opener(directory.as_os_str())
}

pub fn open_url(url: &str) -> io::Result<()> {
    spawn_opener(OsStr::new(url))
}

/// Fails with [`io::ErrorKind::Unsupported`] where the platform has no such page (Linux, and
/// Accessibility outside macOS).
pub fn open_privacy_settings(kind: PermissionKind) -> io::Result<()> {
    let uri = privacy_settings_uri(kind).ok_or(io::ErrorKind::Unsupported)?;
    spawn_opener(OsStr::new(uri))
}

const fn privacy_settings_uri(kind: PermissionKind) -> Option<&'static str> {
    if cfg!(target_os = "macos") {
        match kind {
            PermissionKind::Microphone => {
                Some("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            }
            PermissionKind::Accessibility => Some(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            ),
            PermissionKind::GlobalShortcuts
            | PermissionKind::RemoteDesktop
            | PermissionKind::PasteSupport => None,
        }
    } else if cfg!(target_os = "windows") {
        match kind {
            PermissionKind::Microphone => Some("ms-settings:privacy-microphone"),
            PermissionKind::Accessibility
            | PermissionKind::GlobalShortcuts
            | PermissionKind::RemoteDesktop
            | PermissionKind::PasteSupport => None,
        }
    } else {
        None
    }
}

fn spawn_opener(argument: &OsStr) -> io::Result<()> {
    let mut command = Command::new(OPENER);
    #[cfg(target_os = "linux")]
    if let Some(app_dir) = std::env::var_os("APPDIR").filter(|app_dir| !app_dir.is_empty()) {
        drop_appimage_paths(&mut command, Path::new(&app_dir), std::env::vars_os());
    }
    let mut opener = command
        .arg(argument)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    // Reap the opener so it never lingers as a zombie. `explorer` reports failure even
    // after opening the folder, so its exit status is ignored.
    std::thread::Builder::new()
        .name("whispernow-opener".to_owned())
        .spawn(move || {
            let _ = opener.wait();
        })?;
    Ok(())
}

/// An `AppImage` points search paths such as `LD_LIBRARY_PATH` at its own files, which can keep
/// the system's programs from starting. `xdg-open` still reports success when they do not.
#[cfg(target_os = "linux")]
fn drop_appimage_paths(
    command: &mut Command,
    app_dir: &Path,
    variables: impl Iterator<Item = (OsString, OsString)>,
) {
    for (name, value) in variables {
        let (bundled, kept): (Vec<_>, Vec<_>) =
            std::env::split_paths(&value).partition(|entry| entry.starts_with(app_dir));
        if bundled.is_empty() {
            continue;
        }
        let kept = std::env::join_paths(kept).expect("entries split from a list join again");
        if kept.is_empty() {
            command.env_remove(name);
        } else {
            command.env(name, kept);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn the_opener_gets_the_users_search_paths_without_the_appimages() {
        let variables = [
            (
                "LD_LIBRARY_PATH",
                "/tmp/.mount_App/usr/lib/:/tmp/.mount_App/lib64/:",
            ),
            ("GTK_PATH", "/tmp/.mount_App//usr/lib/gtk-3.0"),
            ("PATH", "/tmp/.mount_App/usr/bin/:/home/user/bin:/usr/bin"),
            ("XDG_DATA_DIRS", "/usr/share:/tmp/.mount_Apple/share"),
            ("GTK_THEME", "Adwaita:dark"),
        ];
        let mut command = Command::new(OPENER);
        drop_appimage_paths(
            &mut command,
            Path::new("/tmp/.mount_App"),
            variables
                .map(|(name, value)| (name.into(), value.into()))
                .into_iter(),
        );
        assert_eq!(
            command.get_envs().collect::<Vec<_>>(),
            [
                (OsStr::new("GTK_PATH"), None),
                (OsStr::new("LD_LIBRARY_PATH"), None),
                (
                    OsStr::new("PATH"),
                    Some(OsStr::new("/home/user/bin:/usr/bin"))
                ),
            ]
        );
    }
}
