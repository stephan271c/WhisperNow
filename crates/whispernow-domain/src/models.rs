//! Capabilities and artifact layouts are data owned by the registry. Consumers
//! must not infer either from a model identifier, display name, or filename.

use std::{fmt, sync::LazyLock, time::Duration};

use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use thiserror::Error;

const DEFAULT_SPEECH_MODEL_ID: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8";
const PARAKEET_110M_ID: &str = "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8";
const RELEASE_BASE: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models";

// Retrained cleanup models get new ids so installed weights cannot outlive their revision.
pub const DEFAULT_CLEANUP_MODEL_ID: &str = "whispernow-lfm3-1.7b-v1-q8_0";
/// Every local cleanup model, the default first.
pub const CLEANUP_MODEL_IDS: [&str; CLEANUP_MODELS.len()] = {
    let mut ids = [""; CLEANUP_MODELS.len()];
    let mut index = 0;
    while index < CLEANUP_MODELS.len() {
        ids[index] = CLEANUP_MODELS[index].id;
        index += 1;
    }
    ids
};
const CLEANUP_MODEL_FILE: &str = "model-Q8_0.gguf";

struct CleanupModel {
    id: &'static str,
    display_name: &'static str,
    /// The Hugging Face repository, as `owner/name`, that publishes the GGUF and the model card.
    repository: &'static str,
    revision: &'static str,
    size_bytes: u64,
    sha256: &'static str,
    benchmark: CleanupBenchmark,
    chat_format: ChatFormat,
    featured: bool,
}

/// The local cleanup models in display order. A released model stays here: saved settings name
/// it, an unknown id loads as the default, and only models here can be deleted. Clear `featured`
/// to retire one. Factual errors (lost and invented facts) are per
/// 1,000 reference words, pooled over 4,170 held-out dictations (the test split, bench-long and
/// bench-noise) and judged by `gpt-6.1-sol` (`cleanup eval`, training/README.md). Latency is the
/// median of `cleanup bench` runs of its 100-word dictation against the patched `llama-server`
/// the app's engine matches, five on an RTX 5070 and three on a Ryzen 9 8945HS. Memory is that
/// server's VRAM, and its resident memory on the CPU with its prompt cache off, as the app has
/// none.
const CLEANUP_MODELS: [CleanupModel; 5] = [
    // LFM3-1.7B-Base fine-tuned for cleanup, under the LFM Open License v1.0.
    CleanupModel {
        id: DEFAULT_CLEANUP_MODEL_ID,
        display_name: "Local cleanup model (LFM3 1.7B)",
        repository: "category271/whispernow-lfm3-1.7b",
        revision: "99fc46e9dcfe6bf45cc0e378c4715a5a5a01603f",
        size_bytes: 1_846_226_080,
        sha256: "6851a43eb59860111c75058ee1fee7b8e2a06ed2810ebddec07e3b08526466a6",
        benchmark: CleanupBenchmark {
            gpu_memory_bytes: 2_227_175_424,
            cpu_memory_bytes: 2_123_636_736,
            factual_errors_per_1000_words: 5.04,
            gpu_latency: Duration::from_millis(253),
            cpu_latency: Duration::from_millis(2_570),
        },
        chat_format: ChatFormat::ChatMl,
        featured: true,
    },
    // LFM2.5-1.2B-Base fine-tuned for cleanup, under the LFM Open License v1.0.
    CleanupModel {
        id: "whispernow-lfm2.5-1.2b-v1-q8_0",
        display_name: "Local cleanup model (LFM2.5 1.2B)",
        repository: "category271/whispernow-lfm2.5-1.2b",
        revision: "dadf980b3dbece9c67dc8e7d46f65b59c9e092ad",
        size_bytes: 1_246_252_256,
        sha256: "0e121fc886fec21ab35aa5a1cdd40872e9278c41435f1cf9d94eba193d93f186",
        benchmark: CleanupBenchmark {
            gpu_memory_bytes: 1_619_001_344,
            cpu_memory_bytes: 1_411_129_344,
            factual_errors_per_1000_words: 6.32,
            gpu_latency: Duration::from_millis(167),
            cpu_latency: Duration::from_millis(2_092),
        },
        chat_format: ChatFormat::ChatMl,
        featured: true,
    },
    // LFM2.5-2.6B-Base fine-tuned for cleanup, under the LFM Open License v1.0.
    CleanupModel {
        id: "whispernow-lfm2.5-2.6b-v1-q8_0",
        display_name: "Local cleanup model (LFM2.5 2.6B)",
        repository: "category271/whispernow-lfm2.5-2.6b",
        revision: "65c7f66a99b4554197d42bde0a524182e715a3d0",
        size_bytes: 2_874_774_112,
        sha256: "1a3eab30c9e3cd9c8e5f3c678bdb78661306dc04803d3075c9a4ca536ff7d217",
        benchmark: CleanupBenchmark {
            gpu_memory_bytes: 3_290_431_488,
            cpu_memory_bytes: 3_115_692_032,
            factual_errors_per_1000_words: 4.88,
            gpu_latency: Duration::from_millis(329),
            cpu_latency: Duration::from_millis(4_066),
        },
        chat_format: ChatFormat::ChatMl,
        featured: false,
    },
    // Qwen3.5-4B-Base fine-tuned for cleanup, under Apache-2.0.
    CleanupModel {
        id: "whispernow-qwen3.5-4b-v1-q8_0",
        display_name: "Local cleanup model (Qwen3.5 4B)",
        repository: "category271/whispernow-qwen3.5-4b",
        revision: "3b271af4ac6f4eb181c3e77dcbfa2252c7605bfd",
        size_bytes: 4_482_395_648,
        sha256: "1abff662c684473823b5e042c2aa806fdfc5b00981fcb5cae818e2ec7d58d963",
        benchmark: CleanupBenchmark {
            gpu_memory_bytes: 5_291_114_496,
            cpu_memory_bytes: 5_302_546_432,
            factual_errors_per_1000_words: 3.01,
            gpu_latency: Duration::from_millis(593),
            cpu_latency: Duration::from_millis(8_252),
        },
        chat_format: ChatFormat::ChatMl,
        featured: false,
    },
    // NVIDIA's Nemotron 3.5 Bolt E4B fine-tuned for cleanup, under OpenMDW-1.1, on Google's
    // Gemma 4 E4B under Apache-2.0.
    CleanupModel {
        id: "whispernow-nemotron-bolt-e4b-v1-q8_0",
        display_name: "Local cleanup model (Nemotron Bolt E4B)",
        repository: "category271/whispernow-nemotron-bolt-e4b",
        revision: "821f34f7feaf490594f733b246b7dffe2d597927",
        size_bytes: 7_972_708_768,
        sha256: "28ebf2933bc295876d72dc9d187af7ffbdec94c4501c27f4b97dd06cd05effed",
        benchmark: CleanupBenchmark {
            gpu_memory_bytes: 5_576_327_168,
            cpu_memory_bytes: 8_370_384_896,
            factual_errors_per_1000_words: 2.59,
            gpu_latency: Duration::from_millis(618),
            cpu_latency: Duration::from_millis(8_338),
        },
        chat_format: ChatFormat::Gemma4,
        featured: true,
    },
];

/// A speech or cleanup model identifier, safe as one filesystem path component.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct ModelId(String);

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum InvalidModelId {
    #[error("model identifier must not be empty")]
    Empty,
    #[error("model identifier must not be a filesystem path component")]
    PathComponent,
    #[error("model identifier must contain only lowercase ASCII letters, digits, '.', '_', or '-'")]
    Character,
}

impl ModelId {
    pub fn new(value: impl Into<String>) -> Result<Self, InvalidModelId> {
        let value = value.into();
        if value.is_empty() {
            return Err(InvalidModelId::Empty);
        }
        if value == "." || value == ".." {
            return Err(InvalidModelId::PathComponent);
        }
        if !value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        }) {
            return Err(InvalidModelId::Character);
        }
        Ok(Self(value))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Default for ModelId {
    fn default() -> Self {
        Self(DEFAULT_SPEECH_MODEL_ID.to_owned())
    }
}

impl<'de> Deserialize<'de> for ModelId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Transducer,
    Whisper,
    SenseVoice,
    Qwen3Asr,
    CohereTranscribe,
    /// The local cleanup model: one GGUF that llama.cpp runs. It does not transcribe.
    Cleanup,
}

impl ModelFamily {
    #[must_use]
    pub const fn is_speech(self) -> bool {
        matches!(
            self,
            Self::Transducer
                | Self::Whisper
                | Self::SenseVoice
                | Self::Qwen3Asr
                | Self::CohereTranscribe
        )
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadPhase {
    Downloading,
    ValidatingArchive,
    Extracting,
    Installing,
    Complete,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAvailability {
    Downloaded,
    NotInstalled,
}

/// The turn markers a cleanup model was trained on: `training/serving/chat_template.jinja` and
/// `chat_template_gemma4.jinja`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatFormat {
    ChatMl,
    Gemma4,
}

/// The files a model needs, as slash-separated paths relative to its directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelLayout {
    Transducer {
        encoder: String,
        decoder: String,
        joiner: String,
        tokens: String,
    },
    Gguf {
        model: String,
        chat_format: ChatFormat,
    },
    Whisper {
        encoder: String,
        decoder: String,
        tokens: String,
    },
    SenseVoice {
        model: String,
        tokens: String,
    },
    /// sherpa-onnx reads the tokenizer as a directory; its three files sit in one.
    Qwen3Asr {
        conv_frontend: String,
        encoder: String,
        decoder: String,
        vocab: String,
        merges: String,
        tokenizer_config: String,
    },
    CohereTranscribe {
        encoder: String,
        decoder: String,
        tokens: String,
    },
}

impl ModelLayout {
    #[must_use]
    pub const fn family(&self) -> ModelFamily {
        match self {
            Self::Transducer { .. } => ModelFamily::Transducer,
            Self::Whisper { .. } => ModelFamily::Whisper,
            Self::SenseVoice { .. } => ModelFamily::SenseVoice,
            Self::Qwen3Asr { .. } => ModelFamily::Qwen3Asr,
            Self::CohereTranscribe { .. } => ModelFamily::CohereTranscribe,
            Self::Gguf { .. } => ModelFamily::Cleanup,
        }
    }

    #[must_use]
    pub fn required_artifacts(&self) -> Vec<&str> {
        match self {
            Self::Transducer {
                encoder,
                decoder,
                joiner,
                tokens,
            } => vec![encoder, decoder, joiner, tokens],
            Self::Gguf { model, .. } => vec![model],
            Self::Whisper {
                encoder,
                decoder,
                tokens,
            }
            | Self::CohereTranscribe {
                encoder,
                decoder,
                tokens,
            } => vec![encoder, decoder, tokens],
            Self::SenseVoice { model, tokens } => vec![model, tokens],
            Self::Qwen3Asr {
                conv_frontend,
                encoder,
                decoder,
                vocab,
                merges,
                tokenizer_config,
            } => vec![
                conv_frontend,
                encoder,
                decoder,
                vocab,
                merges,
                tokenizer_config,
            ],
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RemoteFile {
    pub url: String,
    pub size_bytes: u64,
    /// Lowercase SHA-256 digest.
    pub sha256: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelFile {
    /// The path the model's [`ModelLayout`] names it by.
    pub artifact: String,
    pub remote: RemoteFile,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelSource {
    /// A `.tar.bz2` that holds the files under a directory named after the model.
    Archive(RemoteFile),
    Files(Vec<ModelFile>),
}

impl ModelSource {
    #[must_use]
    pub fn size_bytes(&self) -> u64 {
        match self {
            Self::Archive(archive) => archive.size_bytes,
            Self::Files(files) => files.iter().map(|file| file.remote.size_bytes).sum(),
        }
    }
}

/// A score from one to [`Rating::MAX`]; more is better.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rating(u8);

impl Rating {
    pub const MAX: u8 = 5;

    #[must_use]
    pub const fn new(score: u8) -> Self {
        assert!(score >= 1 && score <= Self::MAX);
        Self(score)
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Where a speech model's English word error rate comes from.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WerSource {
    /// The average over the Open ASR Leaderboard's English test sets.
    Leaderboard,
    /// Not on the leaderboard: placed among the models that are by its rate on the app's
    /// dictation test (`datagen asr-speed`).
    Estimated,
}

/// A speech model's measured accuracy and speed.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechBenchmark {
    /// In percent.
    pub english_wer: f32,
    pub wer_source: WerSource,
    /// Times faster than real time on the CPU, with the app's recognizer settings.
    pub speed: f32,
}

impl SpeechBenchmark {
    #[must_use]
    pub fn accuracy(&self) -> Rating {
        Rating::new(match self.english_wer {
            wer if wer < 5.5 => 5,
            wer if wer <= 6.25 => 4,
            wer if wer <= 7.25 => 3,
            wer if wer <= 9.0 => 2,
            _ => 1,
        })
    }

    #[must_use]
    pub fn speed(&self) -> Rating {
        Rating::new(match self.speed {
            speed if speed >= 50.0 => 5,
            speed if speed >= 24.0 => 4,
            speed if speed >= 10.0 => 3,
            speed if speed >= 2.0 => 2,
            _ => 1,
        })
    }
}

/// A local cleanup model's measured memory, accuracy and latency. Each latency is the time
/// to clean up a dictation of about 100 words.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupBenchmark {
    pub gpu_memory_bytes: u64,
    pub cpu_memory_bytes: u64,
    /// Facts the cleaned text drops, changes or invents, per 1,000 words of the reference.
    pub factual_errors_per_1000_words: f32,
    pub gpu_latency: Duration,
    pub cpu_latency: Duration,
}

impl CleanupBenchmark {
    #[must_use]
    pub fn accuracy(&self) -> Rating {
        Rating::new(match self.factual_errors_per_1000_words {
            errors if errors < 2.75 => 5,
            errors if errors < 3.5 => 4,
            errors if errors < 5.25 => 3,
            errors if errors < 6.5 => 2,
            _ => 1,
        })
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelBenchmark {
    Speech(SpeechBenchmark),
    Cleanup(CleanupBenchmark),
}

fn leaderboard(english_wer: f32, speed: f32) -> SpeechBenchmark {
    SpeechBenchmark {
        english_wer,
        wer_source: WerSource::Leaderboard,
        speed,
    }
}

fn estimated(english_wer: f32, speed: f32) -> SpeechBenchmark {
    SpeechBenchmark {
        english_wer,
        wer_source: WerSource::Estimated,
        speed,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelDefinition {
    pub id: ModelId,
    pub display_name: String,
    pub source: ModelSource,
    pub layout: ModelLayout,
    /// The BCP-47 tags of the languages a speech model transcribes; empty for other models.
    pub languages: Vec<String>,
    pub benchmark: Option<ModelBenchmark>,
    /// Listed ahead of More models.
    pub featured: bool,
}

impl ModelDefinition {
    #[must_use]
    pub const fn family(&self) -> ModelFamily {
        self.layout.family()
    }

    #[must_use]
    pub fn is_recommended(&self) -> bool {
        self.id == ModelId::default()
    }
}

#[derive(Clone, Debug)]
pub struct ModelRegistry {
    models: Vec<ModelDefinition>,
}

impl ModelRegistry {
    /// A registry of `models`; tests use it to point at fixture servers.
    #[must_use]
    pub fn new(models: Vec<ModelDefinition>) -> Self {
        Self { models }
    }

    #[must_use]
    pub fn builtin() -> &'static Self {
        static BUILTIN: LazyLock<ModelRegistry> = LazyLock::new(ModelRegistry::build_builtin);
        &BUILTIN
    }

    /// Speech models in display order. Accuracy is the average English WER on the Open ASR
    /// Leaderboard's 24 Jul 2026 snapshot; Parakeet Unified, `SenseVoice` and Cohere Transcribe
    /// are not listed and are placed by their WER relative to the listed models in
    /// `datagen asr-speed`. Speed is times real time with the app's recognizer settings on a
    /// Ryzen 9 8945HS, measured by `datagen asr-speed` (training/README.md). It decodes Parakeet
    /// with greedy search, so those speeds are scaled by what the app's beam search costs each
    /// model. Its Python package can't run Cohere Transcribe, which was timed against Parakeet
    /// v2's greedy search on the same recordings and scaled.
    fn build_builtin() -> Self {
        let mut models = vec![
            speech(
                DEFAULT_SPEECH_MODEL_ID,
                "Parakeet TDT v2 0.6B (Int8)",
                PARAKEET_V2_INT8.source(),
                ENGLISH,
                leaderboard(5.39, 20.6),
                transducer(Precision::Int8),
            ),
            speech(
                "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16",
                "Parakeet TDT v2 0.6B (FP16)",
                PARAKEET_V2_FP16.source(),
                ENGLISH,
                leaderboard(5.39, 12.1),
                transducer(Precision::Fp16),
            ),
            speech(
                "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
                "Parakeet Unified 0.6B",
                PARAKEET_UNIFIED.source(),
                ENGLISH,
                estimated(5.5, 10.0),
                transducer(Precision::Int8),
            ),
            speech(
                "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
                "Parakeet TDT v3 0.6B",
                PARAKEET_V3.source(),
                PARAKEET_V3_LANGUAGES,
                leaderboard(5.66, 21.2),
                transducer(Precision::Int8),
            ),
            speech(
                PARAKEET_110M_ID,
                "Parakeet TDT 110M",
                // Upstream's Hugging Face repository for this model is empty. Upstream can replace
                // a release asset, and downloads then fail its checks.
                ModelSource::Archive(RemoteFile {
                    url: format!("{RELEASE_BASE}/{PARAKEET_110M_ID}.tar.bz2"),
                    size_bytes: 108_035_095,
                    sha256: "f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b"
                        .to_owned(),
                }),
                ENGLISH,
                leaderboard(6.61, 57.4),
                transducer(Precision::Int8),
            ),
            speech(
                "sherpa-onnx-cohere-transcribe-2.0-nano-int8",
                "Cohere Transcribe 2.0 Nano",
                COHERE_TRANSCRIBE_NANO.source(),
                COHERE_TRANSCRIBE_LANGUAGES,
                estimated(5.1, 16.6),
                cohere_transcribe(),
            ),
            speech(
                "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
                "SenseVoice Small",
                SENSE_VOICE.source(),
                SENSE_VOICE_LANGUAGES,
                estimated(11.0, 55.6),
                sense_voice(),
            ),
            speech(
                "sherpa-onnx-qwen3-asr-0.6b-int8-2026-03-25",
                "Qwen3-ASR 0.6B",
                QWEN3_ASR.source(),
                QWEN3_ASR_LANGUAGES,
                leaderboard(5.61, 5.9),
                qwen3_asr(),
            ),
            speech(
                "sherpa-onnx-whisper-distil-large-v3.5",
                "Whisper Distil Large v3.5",
                WHISPER_DISTIL.source(),
                ENGLISH,
                leaderboard(6.10, 4.9),
                whisper("distil-large-v3.5"),
            ),
            speech(
                "sherpa-onnx-whisper-turbo",
                "Whisper Large v3 Turbo",
                WHISPER_TURBO.source(),
                WHISPER_LANGUAGES,
                leaderboard(7.01, 4.1),
                whisper("turbo"),
            ),
        ];
        models.extend(CLEANUP_MODELS.iter().map(local_cleanup));
        Self::new(models)
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ModelDefinition> {
        self.models.iter().find(|model| model.id.as_str() == id)
    }

    pub fn speech_models(&self) -> impl Iterator<Item = &ModelDefinition> {
        self.models
            .iter()
            .filter(|model| model.family().is_speech())
    }

    #[must_use]
    pub fn models(&self) -> &[ModelDefinition] {
        &self.models
    }
}

struct HubFiles<'a> {
    /// A Hugging Face repository, as `owner/name`.
    repository: &'a str,
    /// A commit, not a branch: a later upload must not change what the digests check.
    revision: &'a str,
    /// Each file's path, size in bytes and SHA-256.
    files: &'a [(&'a str, u64, &'a str)],
}

impl HubFiles<'_> {
    fn source(&self) -> ModelSource {
        let Self {
            repository,
            revision,
            files,
        } = self;
        ModelSource::Files(
            files
                .iter()
                .map(|&(artifact, size_bytes, sha256)| ModelFile {
                    artifact: artifact.to_owned(),
                    remote: RemoteFile {
                        url: format!(
                            "https://huggingface.co/{repository}/resolve/{revision}/{artifact}"
                        ),
                        size_bytes,
                        sha256: sha256.to_owned(),
                    },
                })
                .collect(),
        )
    }
}

const PARAKEET_V2_INT8: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    revision: "c71fb9dd741f3f98f5149db796c59affd29341f3",
    files: &[
        (
            "encoder.int8.onnx",
            652_282_309,
            "928beda4b0aeebed5f577a60d7047a798228073fc3d32782ed3e7526f5760353",
        ),
        (
            "decoder.int8.onnx",
            7_257_753,
            "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
        ),
        (
            "joiner.int8.onnx",
            1_739_080,
            "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
        ),
        (
            "tokens.txt",
            9_384,
            "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
        ),
    ],
};

const PARAKEET_V2_FP16: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16",
    revision: "a6cc4e24ed264a93a17575dad416dacc4238497a",
    files: &[
        (
            "encoder.fp16.onnx",
            1_239_245_548,
            "bb1cc16e8223472b36bd637e2f77725d62b9895eaf609fec6cc91183e2753e38",
        ),
        (
            "decoder.fp16.onnx",
            14_446_596,
            "45b04b71eb29dddeeb560e13a515291615bc541f8f5e9e336004956c0ce1a538",
        ),
        (
            "joiner.fp16.onnx",
            3_456_459,
            "5d9d840eff9a3f3724ebce6d84c52038ee4664a08955c5a69d277f2d9733f9b1",
        ),
        (
            "tokens.txt",
            9_384,
            "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
        ),
    ],
};

const PARAKEET_UNIFIED: HubFiles = HubFiles {
    repository: "csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
    revision: "8c3a10fb13408c7a7054f6898958bf1c64a8d6c7",
    files: &[
        (
            "encoder.int8.onnx",
            654_040_552,
            "6716910b7a0833997fec7a410494c995d70124001a0e9b66d6370d6aced577e0",
        ),
        (
            "decoder.int8.onnx",
            7_257_753,
            "a5e223392c90e75f8144cdb5eb95af7625db389e39edef2bd1a9c872b3298fe6",
        ),
        (
            "joiner.int8.onnx",
            1_735_860,
            "869f43f7d24595c55581ad3bf249a935fb8a71389fbdaa7504b9f46f93140f8a",
        ),
        (
            "tokens.txt",
            8_952,
            "dc0b4584ab2e4ddbf888425c076c61b736e7356a015250db7d307e6f1a8188ff",
        ),
    ],
};

const PARAKEET_V3: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    revision: "1b9656b62082e659d631466eedad15e7fa75b2e0",
    files: &[
        (
            "encoder.int8.onnx",
            653_312_901,
            "75746d7d8c3c386eb12e4a853f97bc821c577f2635aba078777ed3466c5dfd2f",
        ),
        (
            "decoder.int8.onnx",
            11_845_274,
            "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
        ),
        (
            "joiner.int8.onnx",
            6_355_277,
            "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
        ),
        (
            "tokens.txt",
            93_939,
            "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
        ),
    ],
};

const SENSE_VOICE: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    revision: "2365baeacb507f821a0c8120fcee3d484dba7a07",
    files: &[
        (
            "model.int8.onnx",
            239_233_841,
            "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        ),
        (
            "tokens.txt",
            315_894,
            "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        ),
    ],
};

const QWEN3_ASR: HubFiles = HubFiles {
    repository: "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
    revision: "68818b2313fe77bd06f6a7c5068ff3ef59d02b8a",
    files: &[
        (
            "conv_frontend.onnx",
            44_148_281,
            "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
        ),
        (
            "encoder.int8.onnx",
            182_491_662,
            "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
        ),
        (
            "decoder.int8.onnx",
            755_914_231,
            "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771",
        ),
        (
            "tokenizer/vocab.json",
            2_776_833,
            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        ),
        (
            "tokenizer/merges.txt",
            1_671_853,
            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        ),
        (
            "tokenizer/tokenizer_config.json",
            12_487,
            "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
        ),
    ],
};

const WHISPER_DISTIL: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-whisper-distil-large-v3.5",
    revision: "2933155a51e982b9ebd9ca3b7fb80fc78162fa64",
    files: &[
        (
            "distil-large-v3.5-encoder.int8.onnx",
            668_147_593,
            "c30727100ba2dfbe64f2309a2ec44a5049b005d8a6c0acce49952f635083cbdb",
        ),
        (
            "distil-large-v3.5-decoder.int8.onnx",
            314_871_757,
            "7cef98c7b5491ba52a520fd61da957a62e6e64c702c6c8aeac8cdfb146cbdb6a",
        ),
        (
            "distil-large-v3.5-tokens.txt",
            816_730,
            "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
        ),
    ],
};

const WHISPER_TURBO: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-whisper-turbo",
    revision: "2ca6ff69fc878651b770880507669577ac41c2ff",
    files: &[
        (
            "turbo-encoder.int8.onnx",
            674_716_297,
            "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b",
        ),
        (
            "turbo-decoder.int8.onnx",
            361_080_764,
            "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547",
        ),
        (
            "turbo-tokens.txt",
            816_730,
            "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
        ),
    ],
};

const COHERE_TRANSCRIBE_NANO: HubFiles = HubFiles {
    repository: "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8",
    revision: "e8087fbfca7657daa7b26e19b91f4c4ce4f366ac",
    files: &[
        (
            "cohere-encoder.int8.onnx",
            754_558_826,
            "7625f9d004119645e2060e4838ac89eeece62b7908d69b210a4d33af56723104",
        ),
        (
            "cohere-decoder.int8.onnx",
            199_935_724,
            "2cf352c3c11f894d5bee528a5adbaa66751dd541655996085e3fb0d7a52ed706",
        ),
        (
            "tokens.txt",
            207_432,
            "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899",
        ),
    ],
};

const ENGLISH: &[&str] = &["en"];

const PARAKEET_V3_LANGUAGES: &[&str] = &[
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
];

/// Whisper's tokenizer languages, with `jw` written as its BCP-47 tag `jv`.
const WHISPER_LANGUAGES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw", "he",
    "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko", "la",
    "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl",
    "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so",
    "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz",
    "vi", "yi", "yo", "yue", "zh",
];

const SENSE_VOICE_LANGUAGES: &[&str] = &["en", "ja", "ko", "yue", "zh"];

const QWEN3_ASR_LANGUAGES: &[&str] = &[
    "ar", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fil", "fr", "hi", "hu", "id", "it",
    "ja", "ko", "mk", "ms", "nl", "pl", "pt", "ro", "ru", "sv", "th", "tr", "vi", "yue", "zh",
];

const COHERE_TRANSCRIBE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

fn tags(languages: &[&str]) -> Vec<String> {
    languages.iter().map(|&tag| tag.to_owned()).collect()
}

#[derive(Clone, Copy)]
enum Precision {
    Int8,
    Fp16,
}

impl Precision {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Fp16 => "fp16",
        }
    }
}

fn speech(
    id: &str,
    display_name: &str,
    source: ModelSource,
    languages: &[&str],
    benchmark: SpeechBenchmark,
    layout: ModelLayout,
) -> ModelDefinition {
    ModelDefinition {
        id: ModelId::new(id).expect("built-in identifiers are valid"),
        display_name: display_name.to_owned(),
        source,
        layout,
        languages: tags(languages),
        benchmark: Some(ModelBenchmark::Speech(benchmark)),
        featured: false,
    }
}

fn transducer(precision: Precision) -> ModelLayout {
    let precision = precision.as_str();
    ModelLayout::Transducer {
        encoder: format!("encoder.{precision}.onnx"),
        decoder: format!("decoder.{precision}.onnx"),
        joiner: format!("joiner.{precision}.onnx"),
        tokens: "tokens.txt".to_owned(),
    }
}

fn whisper(artifact_prefix: &str) -> ModelLayout {
    ModelLayout::Whisper {
        encoder: format!("{artifact_prefix}-encoder.int8.onnx"),
        decoder: format!("{artifact_prefix}-decoder.int8.onnx"),
        tokens: format!("{artifact_prefix}-tokens.txt"),
    }
}

fn sense_voice() -> ModelLayout {
    ModelLayout::SenseVoice {
        model: "model.int8.onnx".to_owned(),
        tokens: "tokens.txt".to_owned(),
    }
}

fn qwen3_asr() -> ModelLayout {
    ModelLayout::Qwen3Asr {
        conv_frontend: "conv_frontend.onnx".to_owned(),
        encoder: "encoder.int8.onnx".to_owned(),
        decoder: "decoder.int8.onnx".to_owned(),
        vocab: "tokenizer/vocab.json".to_owned(),
        merges: "tokenizer/merges.txt".to_owned(),
        tokenizer_config: "tokenizer/tokenizer_config.json".to_owned(),
    }
}

fn cohere_transcribe() -> ModelLayout {
    ModelLayout::CohereTranscribe {
        encoder: "cohere-encoder.int8.onnx".to_owned(),
        decoder: "cohere-decoder.int8.onnx".to_owned(),
        tokens: "tokens.txt".to_owned(),
    }
}

fn local_cleanup(model: &CleanupModel) -> ModelDefinition {
    ModelDefinition {
        id: ModelId::new(model.id).expect("built-in identifiers are non-empty"),
        display_name: model.display_name.to_owned(),
        source: HubFiles {
            repository: model.repository,
            revision: model.revision,
            files: &[(CLEANUP_MODEL_FILE, model.size_bytes, model.sha256)],
        }
        .source(),
        layout: ModelLayout::Gguf {
            model: CLEANUP_MODEL_FILE.to_owned(),
            chat_format: model.chat_format,
        },
        languages: Vec::new(),
        benchmark: Some(ModelBenchmark::Cleanup(model.benchmark)),
        featured: model.featured,
    }
}
