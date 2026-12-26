use std::sync::Arc;
use whispernow_domain::AppError;

use whispernow_domain::ipc::{
    ClearDataResult, SaveSettingsResponse, SetApiKeyRequest, SettingsView,
};
use whispernow_domain::{
    LlmProvider, ModelId, RecordingMode, SettingChange, Settings, SetupCheckpoint, Shortcut,
};

use super::{Failure, Gateway, run_blocking};
use crate::services::Backend;
use crate::shortcuts::{
    RecordingBinding, ShortcutBinding, ShortcutRegistrationError, cancel_binding, recording_binding,
};

impl Gateway {
    pub(crate) async fn settings_view(&self) -> Result<SettingsView, AppError> {
        self.run_view_command("get_settings", Failure::Published, |backend| {
            Ok(backend.settings.view())
        })
        .await
    }

    async fn run_view_command(
        &self,
        operation: &'static str,
        failure: Failure,
        work: impl FnOnce(Arc<Backend>) -> Result<SettingsView, AppError> + Send + 'static,
    ) -> Result<SettingsView, AppError> {
        let view = self.run_command(operation, failure, work).await?;
        Ok(self.finish_view(view).await)
    }

    /// The UI replaces its whole view with each one it receives, so every view sent to it passes
    /// through here.
    pub(super) async fn finish_view(&self, mut view: SettingsView) -> SettingsView {
        if self.shortcuts_enabled()
            && !self.shortcuts.registration_active()
            && !self.shortcuts.registration_pending()
        {
            let failure = self
                .shortcuts
                .failure()
                .unwrap_or(ShortcutRegistrationError::ConflictOrUnsupported);
            view.warnings.push(failure.summary().to_owned());
        }
        if view.settings.cancel_shortcut.is_some()
            && self.shortcuts.cancel_registration_failure().is_some()
        {
            view.warnings.push("The cancel shortcut could not be activated during the last dictation; choose another key, or cancel from the recording bar or the tray".to_owned());
        }
        let registration = Arc::clone(&self.autostart);
        match run_blocking(move || registration.is_enabled())
            .await
            .and_then(|result| result)
        {
            Ok(enabled) => view.start_on_login = enabled,
            Err(error) => view.warnings.push(error.summary),
        }
        view
    }

    pub(crate) async fn set_api_key(
        &self,
        request: SetApiKeyRequest,
    ) -> Result<SettingsView, AppError> {
        self.run_view_command("set_api_key", Failure::Local, move |backend| {
            backend.settings.set_api_key(&request)
        })
        .await
    }

    pub(crate) async fn clear_api_key(
        &self,
        provider: LlmProvider,
    ) -> Result<SettingsView, AppError> {
        self.run_view_command("clear_api_key", Failure::Local, move |backend| {
            backend.settings.clear_api_key(provider)
        })
        .await
    }

    pub(crate) async fn save_setup_checkpoint(
        &self,
        request: SetupCheckpoint,
    ) -> Result<SettingsView, AppError> {
        self.run_view_command(
            "save_setup_checkpoint",
            Failure::Published,
            move |backend| backend.save_setup_checkpoint(request),
        )
        .await
    }

    pub(crate) async fn select_model(&self, model_id: ModelId) -> Result<SettingsView, AppError> {
        self.run_view_command("select_model", Failure::Local, move |backend| {
            backend.select_model(&model_id)
        })
        .await
    }

    pub(crate) async fn restart_setup(&self) -> Result<SettingsView, AppError> {
        self.run_view_command("restart_setup", Failure::Local, |backend| {
            backend.settings.restart_setup()
        })
        .await
    }

    /// Registers a new recording shortcut before it is saved and swaps the cancel shortcut
    /// after; the backend runs the change's other side effects.
    pub(crate) async fn update_settings(
        &self,
        change: SettingChange,
    ) -> Result<SaveSettingsResponse, AppError> {
        let _native_settings = self.native_settings.lock().await;
        let swaps_cancel = matches!(change, SettingChange::CancelShortcut(_));
        let (mut response, swap) = self
            .save_registering_shortcut(
                "update_settings",
                Failure::Local,
                change,
                |change| match change {
                    SettingChange::RecordingShortcut { shortcut, mode } => Some((shortcut, mode)),
                    _ => None,
                },
                |backend, change| backend.update_settings(&change),
            )
            .await?;
        response.warnings.extend(swap.warning());
        if swaps_cancel {
            self.apply_cancel_shortcut(cancel_binding(&response.settings.settings))
                .await;
        }
        Ok(SaveSettingsResponse {
            settings: self.finish_view(response.settings).await,
            warnings: response.warnings,
        })
    }

    pub(super) async fn complete_setup(
        &self,
        checkpoint: SetupCheckpoint,
    ) -> Result<SaveSettingsResponse, AppError> {
        let _native_settings = self.native_settings.lock().await;
        let (view, swap) = self
            .save_registering_shortcut(
                "complete_setup",
                Failure::Published,
                checkpoint,
                |checkpoint| {
                    Some((
                        &mut checkpoint.recording_shortcut,
                        &mut checkpoint.recording_mode,
                    ))
                },
                |backend, checkpoint| backend.complete_setup(&checkpoint),
            )
            .await?;
        Ok(SaveSettingsResponse {
            settings: self.finish_view(view).await,
            warnings: swap.warning().into_iter().collect(),
        })
    }

    /// Registers the recording shortcut `edit` chooses, if any, before `save` stores `edit`,
    /// and registers the saved one again when the save fails after that registration. The
    /// caller holds `native_settings` throughout.
    async fn save_registering_shortcut<T: Send + 'static, R: Send + 'static>(
        &self,
        operation: &'static str,
        failure: Failure,
        mut edit: T,
        chosen_shortcut: fn(&mut T) -> Option<(&mut Shortcut, &mut RecordingMode)>,
        save: impl FnOnce(Arc<Backend>, T) -> Result<R, AppError> + Send + 'static,
    ) -> Result<(R, ShortcutSwap), AppError> {
        let saved = self.saved_settings(operation, failure).await?;
        let swap = match chosen_shortcut(&mut edit) {
            Some((shortcut, mode)) => self.register_shortcuts(&saved, shortcut, mode).await?,
            None => ShortcutSwap::Unchanged,
        };
        let saving = self
            .run_command(operation, failure, move |backend| save(backend, edit))
            .await;
        if saving.is_err() && swap == ShortcutSwap::Registered {
            self.restore_shortcuts(&saved).await;
        }
        Ok((saving?, swap))
    }

    async fn saved_settings(
        &self,
        operation: &'static str,
        failure: Failure,
    ) -> Result<Settings, AppError> {
        self.run_command(operation, failure, |backend| {
            Ok(backend.settings.snapshot())
        })
        .await
    }

    /// Registers the chosen recording `shortcut` and `mode` in place of `saved`'s, before they
    /// are saved. A refusal leaves `saved`'s registered and writes them back. Shortcuts that
    /// break a rule are left to the save, which refuses them; they register nothing.
    async fn register_shortcuts(
        &self,
        saved: &Settings,
        shortcut: &mut Shortcut,
        mode: &mut RecordingMode,
    ) -> Result<ShortcutSwap, AppError> {
        if saved.recording_shortcut == *shortcut && saved.recording_mode == *mode {
            return Ok(ShortcutSwap::Unchanged);
        }
        let chosen = Settings {
            recording_shortcut: shortcut.clone(),
            recording_mode: *mode,
            ..saved.clone()
        };
        let Some(recording) = recording_binding(&chosen) else {
            return Ok(ShortcutSwap::Unchanged);
        };
        match self.apply_shortcuts(recording).await? {
            Ok(()) => Ok(ShortcutSwap::Registered),
            Err(error) => {
                tracing::warn!(?error, "the new recording shortcut was refused");
                shortcut.clone_from(&saved.recording_shortcut);
                *mode = saved.recording_mode;
                Ok(ShortcutSwap::Refused)
            }
        }
    }

    pub(crate) async fn set_shortcut_capture(&self, capturing: bool) -> Result<(), AppError> {
        let _native_settings = self.native_settings.lock().await;
        let shortcuts = Arc::clone(&self.shortcuts);
        let capture_result = run_blocking(move || shortcuts.set_capturing(capturing)).await?;
        if let Err(error) = capture_result {
            let error = AppError::from(error);
            // Shortcuts that cannot come back after a capture stay off.
            if !capturing {
                self.publish_error(&error);
            }
            return Err(error);
        }
        Ok(())
    }

    /// A hidden or reloaded page cannot finish its capture, so the global shortcuts must not stay
    /// suspended for it.
    pub(crate) async fn abandon_shortcut_capture(&self) {
        if let Err(error) = self.set_shortcut_capture(false).await {
            tracing::warn!(code = error.code, "shortcuts could not be resumed");
        }
    }

    async fn restore_shortcuts(&self, saved: &Settings) {
        let Some(recording) = recording_binding(saved) else {
            tracing::warn!("the saved shortcuts break a rule; none is registered again");
            return;
        };
        match self.apply_shortcuts(recording).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::warn!(?error, "the saved shortcuts could not be registered again");
            }
            Err(error) => {
                tracing::warn!(
                    code = error.code,
                    "the saved shortcuts could not be registered again"
                );
            }
        }
    }

    /// Registers `recording` in place of the current shortcut, which stays registered on a
    /// refusal. The outer error is a registration worker that stopped.
    async fn apply_shortcuts(
        &self,
        recording: RecordingBinding,
    ) -> Result<Result<(), ShortcutRegistrationError>, AppError> {
        let shortcuts = Arc::clone(&self.shortcuts);
        run_blocking(move || shortcuts.apply_update(recording)).await
    }

    /// The cancel shortcut is registered only while a dictation runs, so a refusal surfaces
    /// then, as a settings diagnostic.
    async fn apply_cancel_shortcut(&self, binding: Option<ShortcutBinding>) {
        let shortcuts = Arc::clone(&self.shortcuts);
        if let Err(error) = run_blocking(move || shortcuts.set_cancel_binding(binding)).await {
            tracing::warn!(
                code = error.code,
                "the cancel shortcut could not be applied"
            );
        }
    }

    pub(crate) async fn set_start_on_login(
        &self,
        enabled: bool,
    ) -> Result<SaveSettingsResponse, AppError> {
        let _native_settings = self.native_settings.lock().await;
        self.apply_autostart(enabled).await?;
        Ok(SaveSettingsResponse {
            settings: self.settings_view().await?,
            warnings: Vec::new(),
        })
    }

    async fn apply_autostart(&self, enabled: bool) -> Result<(), AppError> {
        let registration = Arc::clone(&self.autostart);
        run_blocking(move || registration.set_enabled(enabled)).await?
    }

    /// A start-on-login registration that cannot be removed is published as an error; the data
    /// is already gone.
    pub(super) async fn clear_data(&self) -> Result<ClearDataResult, AppError> {
        let _native_settings = self.native_settings.lock().await;
        let result = self
            .run_command("clear_data", Failure::Published, |backend| {
                backend.clear_data()
            })
            .await?;
        if let Err(warning) = self.apply_autostart(false).await {
            self.publish_error(&warning);
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ShortcutSwap {
    Unchanged,
    Registered,
    /// The new shortcut was refused, so the saved one stays registered and is saved again.
    Refused,
}

impl ShortcutSwap {
    fn warning(self) -> Option<String> {
        (self == Self::Refused).then(|| {
            "The recording shortcut could not be activated; the previous shortcut is still in use"
                .to_owned()
        })
    }
}
