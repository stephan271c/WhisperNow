//! macOS, Windows, and `AppImage` installations update in place. Debian and RPM installations
//! belong to the system package manager, so a newer release is only offered through its
//! release page.

use std::{
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use semver::Version;
use tauri::{AppHandle, Manager as _};
use tauri_plugin_updater::{Update, UpdaterExt as _};
use whispernow_domain::ipc::{
    EventPayload, ManualUpdatePackage, UpdateError, UpdatePhase, UpdateProgress, UpdateState,
};
use whispernow_domain::{AppError, ErrorCategory};
use whispernow_platform::open_url;

use crate::progress_throttle::ProgressThrottle;
use crate::services::{Backend, Dictation};

pub(crate) const PERIODIC_CHECK_INTERVAL: Duration = Duration::from_hours(6);
const MAX_RELEASE_NOTES_BYTES: usize = 8 * 1024;
/// How long a download may go without receiving a byte. The builder's `timeout` bounds only
/// the check, and a total limit would cut off a slow large download.
const DOWNLOAD_READ_TIMEOUT: Duration = Duration::from_mins(1);

pub(crate) fn is_newer_stable(current: &Version, release: &Version) -> bool {
    release.pre.is_empty() && release > current
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UpdateDelivery {
    InPlace,
    Manual(ManualUpdatePackage),
}

struct Release {
    version: String,
    notes: Option<String>,
}

struct ManualUpdate {
    release: Release,
    package: ManualUpdatePackage,
}

struct DownloadedUpdate<U> {
    release: Release,
    update: U,
    bytes: Vec<u8>,
}

impl<U> DownloadedUpdate<U> {
    fn ready_phase(&self, error: Option<UpdateError>) -> UpdatePhase {
        UpdatePhase::ReadyToRestart {
            version: self.release.version.clone(),
            release_notes: self.release.notes.clone(),
            error,
        }
    }
}

enum Lifecycle<U> {
    Disabled,
    Idle,
    Checking,
    Downloading {
        release: Release,
        progress: UpdateProgress,
    },
    ManualInstallAvailable {
        update: Arc<ManualUpdate>,
        error: Option<UpdateError>,
    },
    Downloaded {
        download: Arc<DownloadedUpdate<U>>,
        restart: Restart,
    },
    UpToDate,
    Error(UpdateError),
}

enum Restart {
    Ready(Option<UpdateError>),
    Reserved { deferred: bool },
    Installing,
}

struct Updates<U> {
    phase: Lifecycle<U>,
    last_manual: Option<Arc<ManualUpdate>>,
    notification_dismissed: bool,
    /// Whether the user asked for the running check, which then reports its result.
    check_is_manual: bool,
}

impl<U> Updates<U> {
    fn new(enabled: bool) -> Self {
        Self {
            phase: if enabled {
                Lifecycle::Idle
            } else {
                Lifecycle::Disabled
            },
            last_manual: None,
            notification_dismissed: false,
            check_is_manual: false,
        }
    }

    fn snapshot(&self) -> UpdateState {
        let phase = match &self.phase {
            Lifecycle::Disabled => UpdatePhase::Disabled,
            Lifecycle::Idle => UpdatePhase::Idle,
            Lifecycle::Checking => UpdatePhase::Checking,
            Lifecycle::Downloading { release, progress } => UpdatePhase::Downloading {
                version: release.version.clone(),
                release_notes: release.notes.clone(),
                progress: *progress,
            },
            Lifecycle::ManualInstallAvailable { update, error } => {
                UpdatePhase::ManualInstallAvailable {
                    version: update.release.version.clone(),
                    release_notes: update.release.notes.clone(),
                    package: update.package,
                    error: *error,
                }
            }
            Lifecycle::Downloaded { download, restart } => match restart {
                Restart::Ready(error) => download.ready_phase(*error),
                Restart::Reserved { .. } => download.ready_phase(None),
                Restart::Installing => UpdatePhase::Installing {
                    version: download.release.version.clone(),
                    release_notes: download.release.notes.clone(),
                },
            },
            Lifecycle::UpToDate => UpdatePhase::UpToDate,
            Lifecycle::Error(error) => UpdatePhase::Error { error: *error },
        };
        UpdateState {
            phase,
            notification_dismissed: self.notification_dismissed,
            restart_deferred: matches!(
                self.phase,
                Lifecycle::Downloaded {
                    restart: Restart::Reserved { deferred: true },
                    ..
                }
            ),
        }
    }

    /// Whether a check starts. A check asked while one runs joins it.
    fn begin_check(&mut self, manual: bool) -> bool {
        match self.phase {
            Lifecycle::Disabled | Lifecycle::Downloaded { .. } => false,
            Lifecycle::Checking | Lifecycle::Downloading { .. } => {
                self.check_is_manual |= manual;
                false
            }
            Lifecycle::Idle
            | Lifecycle::ManualInstallAvailable { .. }
            | Lifecycle::UpToDate
            | Lifecycle::Error(_) => {
                self.check_is_manual = manual;
                self.phase = Lifecycle::Checking;
                if manual {
                    self.notification_dismissed = false;
                }
                true
            }
        }
    }

    fn up_to_date(&mut self) {
        self.phase = if self.check_is_manual {
            Lifecycle::UpToDate
        } else {
            Lifecycle::Idle
        };
        self.last_manual = None;
    }

    fn found_manual(&mut self, update: ManualUpdate) {
        if self
            .last_manual
            .as_ref()
            .is_none_or(|previous| previous.release.version != update.release.version)
        {
            self.notification_dismissed = false;
        }
        let update = Arc::new(update);
        self.last_manual = Some(Arc::clone(&update));
        self.phase = Lifecycle::ManualInstallAvailable {
            update,
            error: None,
        };
    }

    fn downloading(&mut self, release: Release) {
        self.phase = Lifecycle::Downloading {
            release,
            progress: UpdateProgress {
                downloaded_bytes: 0,
                total_bytes: None,
            },
        };
    }

    fn progress(&mut self, downloaded_bytes: u64, total_bytes: Option<u64>) {
        if let Lifecycle::Downloading { progress, .. } = &mut self.phase {
            *progress = UpdateProgress {
                downloaded_bytes,
                total_bytes,
            };
        }
    }

    fn downloaded(&mut self, update: U, bytes: Vec<u8>) {
        let Lifecycle::Downloading { release, .. } =
            std::mem::replace(&mut self.phase, Lifecycle::Idle)
        else {
            panic!("an update finishes downloading only from the downloading phase");
        };
        self.phase = Lifecycle::Downloaded {
            download: Arc::new(DownloadedUpdate {
                release,
                update,
                bytes,
            }),
            restart: Restart::Ready(None),
        };
        self.notification_dismissed = false;
    }

    /// A scheduled check fails quietly and keeps offering a manual release it found before.
    fn failed(&mut self, code: UpdateError) {
        if self.check_is_manual {
            self.phase = Lifecycle::Error(code);
        } else {
            tracing::warn!(?code, "scheduled update check failed");
            self.phase = self.last_manual.as_ref().map_or(Lifecycle::Idle, |update| {
                Lifecycle::ManualInstallAvailable {
                    update: Arc::clone(update),
                    error: None,
                }
            });
        }
    }

    fn dismiss(&mut self) {
        if matches!(
            self.phase,
            Lifecycle::Downloaded {
                restart: Restart::Ready(_) | Restart::Reserved { .. },
                ..
            } | Lifecycle::ManualInstallAvailable { .. }
        ) {
            self.notification_dismissed = true;
        }
    }

    fn release_page(&self) -> Option<String> {
        if let Lifecycle::ManualInstallAvailable { update, .. } = &self.phase {
            Some(format!(
                "{}/releases/tag/v{}",
                env!("CARGO_PKG_REPOSITORY"),
                update.release.version,
            ))
        } else {
            None
        }
    }

    fn reserve_restart(&mut self, dictating: bool) -> bool {
        let Lifecycle::Downloaded {
            restart: restart @ Restart::Ready(_),
            ..
        } = &mut self.phase
        else {
            return false;
        };
        *restart = Restart::Reserved {
            deferred: dictating,
        };
        true
    }

    fn installing(&mut self) -> Arc<DownloadedUpdate<U>> {
        let Lifecycle::Downloaded {
            download,
            restart: restart @ Restart::Reserved { .. },
        } = &mut self.phase
        else {
            panic!("an update installs only after reserving a restart");
        };
        *restart = Restart::Installing;
        Arc::clone(download)
    }

    fn restore_ready(&mut self, error: Option<UpdateError>) {
        let Lifecycle::Downloaded {
            restart: restart @ (Restart::Reserved { .. } | Restart::Installing),
            ..
        } = &mut self.phase
        else {
            panic!("an update is restored only after reserving a restart");
        };
        *restart = Restart::Ready(error);
    }

    fn finish_install_worker(
        &mut self,
        result: Result<Result<(), AppError>, tokio::task::JoinError>,
        dictation: &Dictation,
    ) -> Result<(), AppError> {
        result.unwrap_or_else(|error| {
            tracing::error!(
                panicked = error.is_panic(),
                cancelled = error.is_cancelled(),
                "update installer worker stopped"
            );
            dictation.end_update();
            self.restore_ready(Some(UpdateError::InstallFailed));
            Err(AppError::new(
                ErrorCategory::General,
                "worker_stopped",
                "The update installer stopped before installation completed",
            ))
        })
    }
}

pub(crate) struct UpdateController {
    app: AppHandle,
    backend: Arc<Backend>,
    updates: Mutex<Updates<Update>>,
}

impl UpdateController {
    pub(crate) fn new(app: AppHandle, backend: Arc<Backend>, enabled: bool) -> Arc<Self> {
        Arc::new(Self {
            app,
            backend,
            updates: Mutex::new(Updates::new(enabled)),
        })
    }

    pub(crate) fn snapshot(&self) -> UpdateState {
        self.lock().snapshot()
    }

    fn lock(&self) -> MutexGuard<'_, Updates<Update>> {
        self.updates.lock().expect("updater state lock poisoned")
    }

    /// Publishes under the lock, on the channel the application state uses, so events arrive in
    /// the order things happened.
    fn update<T>(&self, change: impl FnOnce(&mut Updates<Update>) -> T) -> T {
        let mut updates = self.lock();
        let result = change(&mut updates);
        self.backend
            .state
            .events()
            .publish(EventPayload::UpdateChanged {
                state: updates.snapshot(),
            });
        result
    }

    /// A check asked while one runs joins it and returns the current state.
    pub(crate) async fn check(&self, manual: bool) -> UpdateState {
        if self.update(|updates| updates.begin_check(manual))
            && let Err(code) = self.check_and_download().await
        {
            self.update(|updates| updates.failed(code));
        }
        self.snapshot()
    }

    pub(crate) async fn check_manual(&self) -> Result<UpdateState, AppError> {
        self.backend.state.refuse_during_maintenance()?;
        Ok(self.check(true).await)
    }

    async fn check_and_download(&self) -> Result<(), UpdateError> {
        let route = update_route(
            std::env::consts::OS,
            std::env::consts::ARCH,
            tauri::utils::platform::bundle_type().as_ref(),
        )?;
        let exit_app = self.app.clone();
        let mut builder = self
            .app
            .updater_builder()
            .timeout(Duration::from_secs(30))
            .configure_client(|client| client.read_timeout(DOWNLOAD_READ_TIMEOUT))
            // The Windows installer exits the process itself.
            .on_before_exit(move || {
                shut_down_for_update(&exit_app);
                exit_app.cleanup_before_exit();
            });
        if let Some(target) = route.target {
            builder = builder.target(target);
        }
        let update = builder
            .build()
            .map_err(|error| updater_error(error, UpdateStep::Check))?
            .check()
            .await
            .map_err(|error| updater_error(error, UpdateStep::Check))?;
        let Some(update) = update else {
            self.update(Updates::up_to_date);
            return Ok(());
        };
        let release = Release {
            version: update.version.clone(),
            notes: sanitize_release_notes(update.body.as_deref()),
        };
        if let UpdateDelivery::Manual(package) = route.delivery {
            let manual = ManualUpdate { release, package };
            self.update(|updates| updates.found_manual(manual));
            return Ok(());
        }
        self.update(|updates| updates.downloading(release));
        let mut downloaded = 0_u64;
        let mut throttle = ProgressThrottle::default();
        let bytes = update
            .download(
                |chunk, total| {
                    downloaded = downloaded.saturating_add(chunk as u64);
                    if throttle.poll_due(Instant::now(), downloaded, total) {
                        self.update(|updates| updates.progress(downloaded, total));
                    }
                },
                || {},
            )
            .await
            .map_err(|error| updater_error(error, UpdateStep::Download))?;
        self.update(|updates| updates.downloaded(update, bytes));
        Ok(())
    }

    pub(crate) fn dismiss(&self) -> UpdateState {
        self.update(Updates::dismiss);
        self.snapshot()
    }

    /// The page address never crosses the webview boundary; it is derived here from the
    /// release's version.
    pub(crate) fn open_release_page(&self) -> UpdateState {
        let Some(release_page) = self.lock().release_page() else {
            return self.snapshot();
        };
        let error = open_url(&release_page)
            .inspect_err(|error| tracing::warn!(%error, "could not open the release page"))
            .err()
            .map(|_| UpdateError::ReleasePageUnavailable);
        self.update(|updates| {
            if let Lifecycle::ManualInstallAvailable { error: current, .. } = &mut updates.phase {
                *current = error;
            }
        });
        self.snapshot()
    }

    pub(crate) async fn restart_to_update(self: &Arc<Self>) -> Result<UpdateState, AppError> {
        let dictating = self.backend.state.snapshot().phase.is_busy();
        if !self.update(|updates| updates.reserve_restart(dictating)) {
            return Ok(self.snapshot());
        }
        let controller = Arc::clone(self);
        let result = tokio::task::spawn_blocking(move || controller.install()).await;
        self.update(|updates| updates.finish_install_worker(result, &self.backend.dictation))?;
        Ok(self.snapshot())
    }

    /// Runs on a blocking worker: waiting for the dictation, installing and shutting down all
    /// block.
    fn install(&self) -> Result<(), AppError> {
        let dictation = &self.backend.dictation;
        if let Err(error) = dictation.begin_update() {
            self.update(|updates| updates.restore_ready(None));
            return Err(error);
        }
        let download = self.update(Updates::installing);
        match download.update.install(&download.bytes) {
            Ok(()) => {
                shut_down_for_update(&self.app);
                self.app.request_restart();
            }
            Err(error) => {
                dictation.end_update();
                let code = updater_error(error, UpdateStep::Install);
                self.update(|updates| updates.restore_ready(Some(code)));
            }
        }
        Ok(())
    }
}

fn sanitize_release_notes(notes: Option<&str>) -> Option<String> {
    let notes = notes?.trim();
    if notes.is_empty() {
        return None;
    }
    let mut output = String::with_capacity(notes.len().min(MAX_RELEASE_NOTES_BYTES));
    for character in notes.chars() {
        if output.len() + character.len_utf8() > MAX_RELEASE_NOTES_BYTES {
            break;
        }
        if !character.is_control() || matches!(character, '\n' | '\r' | '\t') {
            output.push(character);
        }
    }
    Some(output)
}

#[derive(Debug, Eq, PartialEq)]
struct UpdateRoute {
    /// Explicit updater target; `None` keeps the plugin's own `{os}-{arch}` selection.
    target: Option<String>,
    delivery: UpdateDelivery,
}

/// Routes each installation format. Linux formats read their own signed target, because a
/// generic Linux entry could hand a Debian installation an RPM or an `AppImage`.
fn update_route(
    os: &str,
    architecture: &str,
    bundle: Option<&tauri::utils::config::BundleType>,
) -> Result<UpdateRoute, UpdateError> {
    use tauri::utils::config::BundleType;

    if os != "linux" {
        return Ok(UpdateRoute {
            target: None,
            delivery: UpdateDelivery::InPlace,
        });
    }
    // The release matrix builds Linux packages for x86-64 only.
    if architecture != "x86_64" {
        return Err(UpdateError::UnsupportedTarget);
    }
    let (format, delivery) = match bundle {
        Some(BundleType::AppImage) => ("appimage", UpdateDelivery::InPlace),
        Some(BundleType::Deb) => ("deb", UpdateDelivery::Manual(ManualUpdatePackage::Deb)),
        Some(BundleType::Rpm) => ("rpm", UpdateDelivery::Manual(ManualUpdatePackage::Rpm)),
        _ => return Err(UpdateError::UnsupportedTarget),
    };
    Ok(UpdateRoute {
        target: Some(format!("linux-{architecture}-{format}")),
        delivery,
    })
}

#[tauri::command]
#[allow(
    clippy::needless_pass_by_value,
    reason = "Tauri command state injection requires an owned State wrapper"
)]
pub(crate) fn get_update_state(controller: tauri::State<'_, Arc<UpdateController>>) -> UpdateState {
    controller.snapshot()
}

#[tauri::command]
pub(crate) async fn check_for_updates(
    controller: tauri::State<'_, Arc<UpdateController>>,
) -> Result<UpdateState, AppError> {
    controller.check_manual().await
}

#[tauri::command]
#[allow(
    clippy::needless_pass_by_value,
    reason = "Tauri command state injection requires an owned State wrapper"
)]
pub(crate) fn dismiss_update(controller: tauri::State<'_, Arc<UpdateController>>) -> UpdateState {
    controller.dismiss()
}

#[tauri::command]
pub(crate) async fn restart_to_update(
    controller: tauri::State<'_, Arc<UpdateController>>,
) -> Result<UpdateState, AppError> {
    controller.inner().restart_to_update().await
}

/// Only the first call shuts down.
fn shut_down_for_update(app: &AppHandle) {
    let state = app.state::<crate::gateway::Gateway>();
    if state.begin_shutdown() {
        crate::hide_recording_bar(app);
        crate::hide_settings_window(app);
        state.finish_shutdown();
    }
}

#[tauri::command]
#[allow(
    clippy::needless_pass_by_value,
    reason = "Tauri command state injection requires an owned State wrapper"
)]
pub(crate) fn open_update_release_page(
    controller: tauri::State<'_, Arc<UpdateController>>,
) -> UpdateState {
    controller.open_release_page()
}

#[derive(Clone, Copy, Debug)]
enum UpdateStep {
    Check,
    Download,
    Install,
}

fn updater_error(error: tauri_plugin_updater::Error, step: UpdateStep) -> UpdateError {
    use tauri_plugin_updater::Error;

    tracing::warn!(%error, ?step, "update failed");
    match error {
        Error::Minisign(_)
        | Error::Base64(_)
        | Error::SignatureUtf8(_)
        | Error::SignedVersionMismatch { .. }
        | Error::MissingSignedVersion => UpdateError::InvalidSignature,
        Error::TargetNotFound(_)
        | Error::TargetsNotFound(_)
        | Error::UnsupportedArch
        | Error::UnsupportedOs => UpdateError::UnsupportedTarget,
        Error::Serialization(_) | Error::Semver(_) | Error::UrlParse(_) => {
            UpdateError::MalformedMetadata
        }
        Error::ReleaseNotFound => UpdateError::ServerUnavailable,
        Error::Reqwest(error) if error.is_connect() => UpdateError::Offline,
        Error::Reqwest(_) | Error::Network(_) => match step {
            UpdateStep::Check => UpdateError::ServerUnavailable,
            UpdateStep::Download => UpdateError::DownloadInterrupted,
            UpdateStep::Install => UpdateError::InstallFailed,
        },
        Error::Io(error) => match step {
            UpdateStep::Install => match error.kind() {
                std::io::ErrorKind::PermissionDenied => UpdateError::InsufficientPrivileges,
                std::io::ErrorKind::ReadOnlyFilesystem => UpdateError::ReadOnlyFilesystem,
                _ => UpdateError::InstallFailed,
            },
            UpdateStep::Download => UpdateError::DownloadInterrupted,
            UpdateStep::Check => UpdateError::Internal,
        },
        Error::DebInstallFailed | Error::PackageInstallFailed | Error::InvalidUpdaterFormat => {
            UpdateError::InstallFailed
        }
        _ => match step {
            UpdateStep::Install => UpdateError::InstallFailed,
            UpdateStep::Check | UpdateStep::Download => UpdateError::Internal,
        },
    }
}

pub(crate) fn spawn_periodic_checks(controller: Arc<UpdateController>) {
    tauri::async_runtime::spawn(async move {
        let mut interval = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_secs(20),
            PERIODIC_CHECK_INTERVAL,
        );
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let _ = controller.check(false).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Update states holding a fake downloaded update.
    fn updates() -> Updates<&'static str> {
        Updates::new(true)
    }

    fn release(version: &str) -> Release {
        Release {
            version: version.to_owned(),
            notes: Some("notes".to_owned()),
        }
    }

    fn manual(version: &str) -> ManualUpdate {
        ManualUpdate {
            release: release(version),
            package: ManualUpdatePackage::Deb,
        }
    }

    fn version(value: &str) -> Version {
        Version::parse(value).expect("a version")
    }

    #[test]
    fn only_a_newer_stable_release_is_offered() {
        assert!(is_newer_stable(&version("0.2.0"), &version("0.2.1")));
        for candidate in ["0.2.0", "0.1.9", "0.2.1-rc.1"] {
            assert!(
                !is_newer_stable(&version("0.2.0"), &version(candidate)),
                "{candidate}"
            );
        }
    }

    #[test]
    fn installation_formats_choose_delivery_and_unsupported_linux_targets_are_refused() {
        use tauri::utils::config::BundleType;

        let route = |target: &str, delivery| {
            Ok(UpdateRoute {
                target: Some(target.to_owned()),
                delivery,
            })
        };
        assert_eq!(
            update_route("linux", "x86_64", Some(&BundleType::Deb)),
            route(
                "linux-x86_64-deb",
                UpdateDelivery::Manual(ManualUpdatePackage::Deb)
            )
        );
        assert_eq!(
            update_route("linux", "x86_64", Some(&BundleType::Rpm)),
            route(
                "linux-x86_64-rpm",
                UpdateDelivery::Manual(ManualUpdatePackage::Rpm)
            )
        );
        assert_eq!(
            update_route("linux", "x86_64", Some(&BundleType::AppImage)),
            route("linux-x86_64-appimage", UpdateDelivery::InPlace)
        );
        assert_eq!(
            update_route("macos", "x86_64", Some(&BundleType::App)),
            Ok(UpdateRoute {
                target: None,
                delivery: UpdateDelivery::InPlace,
            })
        );
        for (architecture, bundle) in [("x86_64", None), ("aarch64", Some(BundleType::AppImage))] {
            assert_eq!(
                update_route("linux", architecture, bundle.as_ref()),
                Err(UpdateError::UnsupportedTarget),
                "{architecture} {bundle:?}"
            );
        }
    }

    #[test]
    fn a_package_release_is_offered_through_its_release_page() {
        let mut updates = updates();
        assert!(updates.begin_check(true));
        updates.found_manual(manual("0.2.1"));
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::ManualInstallAvailable {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                package: ManualUpdatePackage::Deb,
                error: None,
            }
        );
        assert_eq!(
            updates.release_page().as_deref(),
            Some("https://github.com/stephan271c/WhisperNow/releases/tag/v0.2.1")
        );
        assert!(!updates.reserve_restart(false), "nothing is installed");

        updates.dismiss();
        assert!(updates.begin_check(false));
        updates.found_manual(manual("0.2.1"));
        assert!(
            updates.snapshot().notification_dismissed,
            "the same release stays dismissed"
        );
        assert!(updates.begin_check(false));
        updates.found_manual(manual("0.2.2"));
        assert!(
            !updates.snapshot().notification_dismissed,
            "a newer release is announced again"
        );

        assert!(updates.begin_check(true));
        updates.up_to_date();
        assert_eq!(updates.snapshot().phase, UpdatePhase::UpToDate);
        assert_eq!(updates.release_page(), None);
    }

    #[test]
    fn a_scheduled_failure_is_quiet_and_keeps_the_offer_but_a_manual_one_is_visible() {
        let mut updates = updates();
        updates.begin_check(false);
        updates.failed(UpdateError::Offline);
        assert_eq!(updates.snapshot().phase, UpdatePhase::Idle);

        updates.begin_check(false);
        updates.found_manual(manual("0.2.1"));
        updates.begin_check(false);
        updates.failed(UpdateError::ServerUnavailable);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::ManualInstallAvailable {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                package: ManualUpdatePackage::Deb,
                error: None,
            }
        );

        updates.begin_check(true);
        updates.failed(UpdateError::InvalidSignature);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Error {
                error: UpdateError::InvalidSignature,
            }
        );
        let UpdatePhase::Error { error } = updates.snapshot().phase else {
            panic!("manual failure");
        };
        assert!(!error.is_recoverable());
        assert_eq!(updates.release_page(), None);
    }

    #[test]
    fn a_download_that_stalls_fails_and_a_new_check_can_start() {
        let mut updates = updates();
        assert!(updates.begin_check(false));
        updates.downloading(release("0.2.1"));
        updates.progress(2, Some(4));
        assert!(!updates.begin_check(true), "the running download is joined");

        updates.failed(UpdateError::DownloadInterrupted);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Error {
                error: UpdateError::DownloadInterrupted,
            }
        );
        assert!(updates.begin_check(true));
    }

    #[test]
    fn a_manual_check_joining_a_scheduled_one_reports_its_result() {
        let mut updates = updates();
        assert!(updates.begin_check(false));
        assert!(!updates.begin_check(true), "the running check is joined");
        updates.failed(UpdateError::Offline);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Error {
                error: UpdateError::Offline,
            }
        );
    }

    #[test]
    fn a_downloaded_update_survives_dismissal_and_a_failed_install() {
        let mut updates = updates();
        updates.begin_check(true);
        updates.downloading(release("0.2.1"));
        updates.progress(2, Some(4));
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Downloading {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                progress: UpdateProgress {
                    downloaded_bytes: 2,
                    total_bytes: Some(4),
                },
            }
        );
        updates.downloaded("update", vec![1, 2, 3, 4]);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::ReadyToRestart {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                error: None,
            }
        );
        updates.dismiss();
        assert!(updates.snapshot().notification_dismissed);
        assert!(
            !updates.begin_check(true),
            "no check replaces a ready update"
        );

        assert!(updates.reserve_restart(false));
        let download = updates.installing();
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Installing {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
            }
        );
        assert!(!updates.begin_check(true), "no check runs while installing");
        assert!(!updates.reserve_restart(false));
        updates.restore_ready(Some(UpdateError::InstallFailed));
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::ReadyToRestart {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                error: Some(UpdateError::InstallFailed),
            }
        );
        assert!(updates.reserve_restart(false), "the install can be retried");
        assert!(Arc::ptr_eq(&download, &updates.installing()));
    }

    #[test]
    fn a_failed_installer_worker_restores_the_download_and_dictation_admission() {
        let fixture = crate::services::Fixture::new();
        fixture.flush();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let mut updates = updates();
        updates.begin_check(true);
        updates.downloading(release("0.2.1"));
        updates.downloaded("update", vec![1, 2, 3, 4]);
        fixture
            .dictation
            .start(crate::services::RecordingTrigger::Toggle)
            .expect("start dictation");
        assert!(updates.reserve_restart(fixture.state.snapshot().phase.is_busy()));
        assert!(updates.snapshot().restart_deferred);
        assert!(
            !updates.reserve_restart(true),
            "the restart is already reserved"
        );
        assert!(
            !updates.begin_check(true),
            "no check replaces a reserved update"
        );
        fixture.dictation.cancel().expect("finish test dictation");
        fixture.flush();
        fixture.dictation.begin_update().expect("begin update");
        let download = updates.installing();
        assert_eq!(
            fixture.state.snapshot().phase,
            crate::services::Phase::Updating
        );
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::Installing {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
            }
        );
        assert!(!updates.snapshot().restart_deferred);
        let original_download = Arc::downgrade(&download);

        let result = runtime.block_on(async move {
            tokio::task::spawn_blocking(move || -> Result<(), AppError> {
                drop(download);
                panic!("installer worker failed");
            })
            .await
        });
        assert!(result.as_ref().expect_err("worker failed").is_panic());
        let error = updates
            .finish_install_worker(result, &fixture.dictation)
            .expect_err("worker failure reaches the caller");

        assert_eq!(error.code, "worker_stopped");
        assert_eq!(error.category, ErrorCategory::General);
        assert_eq!(fixture.state.snapshot().phase, crate::services::Phase::Idle);
        assert_eq!(
            updates.snapshot().phase,
            UpdatePhase::ReadyToRestart {
                version: "0.2.1".to_owned(),
                release_notes: Some("notes".to_owned()),
                error: Some(UpdateError::InstallFailed),
            }
        );
        assert!(!updates.snapshot().restart_deferred);
        assert!(!updates.begin_check(true), "the download remains ready");
        assert!(updates.reserve_restart(false), "retry the installation");
        assert!(matches!(
            updates.snapshot().phase,
            UpdatePhase::ReadyToRestart { error: None, .. }
        ));
        fixture
            .dictation
            .begin_update()
            .expect("retry the update phase");
        let retry = updates.installing();
        assert!(Arc::ptr_eq(
            &original_download.upgrade().expect("original download"),
            &retry
        ));
        assert_eq!(retry.bytes, [1, 2, 3, 4]);
        assert_eq!(retry.update, "update");
        fixture.dictation.end_update();
        fixture
            .dictation
            .start(crate::services::RecordingTrigger::Toggle)
            .expect("dictation is admitted after recovery");
        assert!(fixture.state.snapshot().phase.is_busy());
        fixture.dictation.cancel().expect("cancel test dictation");
        fixture.flush();
    }

    #[test]
    fn install_io_errors_have_install_specific_codes() {
        for (kind, expected) in [
            (
                std::io::ErrorKind::PermissionDenied,
                UpdateError::InsufficientPrivileges,
            ),
            (
                std::io::ErrorKind::ReadOnlyFilesystem,
                UpdateError::ReadOnlyFilesystem,
            ),
            (std::io::ErrorKind::Other, UpdateError::InstallFailed),
        ] {
            let error = tauri_plugin_updater::Error::Io(std::io::Error::from(kind));
            assert_eq!(updater_error(error, UpdateStep::Install), expected);
        }
        assert_eq!(
            updater_error(
                tauri_plugin_updater::Error::Io(std::io::Error::other("download")),
                UpdateStep::Download,
            ),
            UpdateError::DownloadInterrupted
        );
    }

    #[test]
    fn release_notes_are_plain_bounded_text() {
        let notes = format!(
            "<script>alert(1)</script>{}",
            "x".repeat(MAX_RELEASE_NOTES_BYTES)
        );
        let safe = sanitize_release_notes(Some(&notes)).expect("notes");
        assert!(safe.len() <= MAX_RELEASE_NOTES_BYTES);
        assert!(safe.contains("<script>"));
        assert_eq!(
            sanitize_release_notes(Some("Fix\0es\u{7}\nNext\tstep\r\nDone\u{7f}")),
            Some("Fixes\nNext\tstep\r\nDone".to_owned())
        );
    }
}
