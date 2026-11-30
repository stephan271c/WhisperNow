use std::{
    fs,
    sync::{Arc, Mutex},
};

use tempfile::TempDir;
use whispernow_core::audio::{
    AudioBlock, AudioCapture, AudioInput, AudioInputError, AudioLevelSummary, AudioSink,
};
use whispernow_domain::ipc::AudioDevice;
use whispernow_domain::{
    AppError, AudioDeviceId, EntryId, EntryStatus, HistoryLimit, HistoryRetention, ModelDefinition,
    ModelId, NewHistoryEntry, Settings, UtcMillis,
};
use whispernow_platform::{AppPaths, MemoryCredentialStore, SettingsStore};

use super::{
    Backend, Events,
    history::HistoryStore,
    settings::SavedSettings,
    state::{State, StateCell},
};

/// Inserts a dictation of `text` into a history that keeps everything.
pub(crate) fn insert_entry(
    history: &HistoryStore,
    text: &str,
    audio: Option<&[f32]>,
) -> Result<EntryId, AppError> {
    history.insert(
        NewHistoryEntry {
            created_at: UtcMillis::now(),
            duration_millis: 1_000,
            raw_text: Some(text.to_owned()),
            cleaned_text: None,
            status: EntryStatus::Ok,
            error: None,
            asr_model_id: ModelId::default(),
        },
        audio,
        HistoryLimit::Unlimited,
        HistoryRetention::Forever,
    )
}

enum Start {
    Never,
    Samples(Vec<f32>),
    Levels(Vec<AudioLevelSummary>),
    Refuse(AudioInputError),
}

pub(crate) struct FakeAudioInput {
    pub(crate) calls: Arc<Mutex<Vec<&'static str>>>,
    devices: Result<Vec<AudioDevice>, AudioInputError>,
    start: Start,
    before_start: Option<Box<dyn Fn() + Send + Sync>>,
}

impl FakeAudioInput {
    fn with(start: Start) -> Self {
        Self {
            calls: Arc::default(),
            devices: Ok(Vec::new()),
            start,
            before_start: None,
        }
    }

    pub(crate) fn recording(samples: Vec<f32>) -> Self {
        Self::with(Start::Samples(samples))
    }

    /// Windows whose levels rise from silence to full scale.
    pub(crate) fn levels() -> Self {
        Self::with(Start::Levels(
            (0_u8..100)
                .map(|step| {
                    let rms = f32::from(step) / 99.0;
                    AudioLevelSummary {
                        peak: rms,
                        rms,
                        sample_count: 800,
                    }
                })
                .collect(),
        ))
    }

    pub(crate) fn hearing(window: AudioLevelSummary) -> Self {
        Self::with(Start::Levels(vec![window; 100]))
    }

    pub(crate) fn refusing(error: AudioInputError) -> Self {
        Self::with(Start::Refuse(error))
    }

    pub(crate) fn listing(devices: Result<Vec<AudioDevice>, AudioInputError>) -> Self {
        Self {
            devices,
            ..Self::with(Start::Never)
        }
    }

    pub(crate) fn before_start(mut self, hook: impl Fn() + Send + Sync + 'static) -> Self {
        self.before_start = Some(Box::new(hook));
        self
    }
}

impl AudioInput for FakeAudioInput {
    fn list_input_devices(&self) -> Result<Vec<AudioDevice>, AudioInputError> {
        self.devices.clone()
    }

    fn start(
        &self,
        _device: Option<AudioDeviceId>,
        sink: Arc<dyn AudioSink>,
    ) -> Result<Box<dyn AudioCapture>, AudioInputError> {
        if let Some(hook) = &self.before_start {
            hook();
        }
        self.calls.lock().expect("calls").push("start");
        match &self.start {
            Start::Never => panic!("this test does not record audio"),
            Start::Refuse(error) => return Err(error.clone()),
            Start::Samples(samples) => sink.samples(AudioBlock::new(samples.clone())),
            Start::Levels(windows) => {
                for window in windows {
                    sink.observe(*window);
                }
            }
        }
        Ok(Box::new(FakeCapture(Arc::clone(&self.calls))))
    }
}

struct FakeCapture(Arc<Mutex<Vec<&'static str>>>);

impl AudioCapture for FakeCapture {
    fn stop(self: Box<Self>) -> Result<(), AudioInputError> {
        self.0.lock().expect("calls").push("stop");
        Ok(())
    }
}

pub(crate) struct SettingsHarness {
    pub(crate) root: TempDir,
    pub(crate) paths: AppPaths,
    pub(crate) credentials: Arc<MemoryCredentialStore>,
    pub(crate) persistence: Arc<SettingsStore>,
    pub(crate) state: Arc<StateCell>,
    pub(crate) settings: Arc<SavedSettings>,
}

impl SettingsHarness {
    pub(crate) fn new(saved: Settings) -> Self {
        let root = tempfile::tempdir().expect("temporary root");
        let paths = AppPaths::under(root.path());
        fs::create_dir_all(paths.config_dir()).expect("config directory");
        let credentials = Arc::new(MemoryCredentialStore::default());
        let persistence = Arc::new(SettingsStore::with_store(
            paths.clone(),
            credentials.clone(),
        ));
        let state = Arc::new(StateCell::new(
            State::new(ModelId::default()),
            Events::channel().0,
        ));
        let settings = Arc::new(SavedSettings::new(
            Arc::clone(&persistence),
            Arc::clone(&state),
            saved,
        ));
        Self {
            root,
            paths,
            credentials,
            persistence,
            state,
            settings,
        }
    }
}

pub(crate) fn install_artifacts(paths: &AppPaths, model: &ModelDefinition) {
    for artifact in model.layout.required_artifacts() {
        let path = paths.models_dir().join(model.id.as_str()).join(artifact);
        fs::create_dir_all(path.parent().expect("artifact parent")).expect("model directory");
        fs::write(path, b"fixture").expect("model artifact");
    }
}

pub(crate) fn shut_down(backend: &Backend) {
    backend.request_shutdown();
    backend.shutdown();
}
