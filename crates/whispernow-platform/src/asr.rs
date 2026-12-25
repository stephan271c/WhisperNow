use std::path::Path;

use sherpa_onnx::{
    OfflineCohereTranscribeModelConfig, OfflineQwen3ASRModelConfig, OfflineRecognizer,
    OfflineRecognizerConfig, OfflineSenseVoiceModelConfig, OfflineTransducerModelConfig,
    OfflineWhisperModelConfig,
};
use whispernow_core::{
    ResolvedModel,
    asr::{AsrEngine, AsrError},
    audio::TARGET_SAMPLE_RATE,
};
use whispernow_domain::{ModelId, ModelLayout, VocabularyReplacement};

use crate::phrase_boost::WordPieces;

const THREAD_COUNT: i32 = 4;
const TRANSDUCER_FEATURE_DIM: i32 = 80;
const GREEDY_SEARCH: &str = "greedy_search";
/// The only transducer search that can favour phrases.
const BEAM_SEARCH: &str = "modified_beam_search";
/// Measured with 5 to 35 rules. At 2, about twice as many words outside the rules changed, and at 3
/// names from the rules turned up in ordinary speech.
const HOTWORDS_SCORE: f32 = 1.5;
/// Added for each piece beam search writes. Without it the search can skip a sentence after a pause:
/// Parakeet v3 lost one in 5 of 40 test dictations, and v2 in 1 of 160. 0.15 kept them all; 0.5 put
/// stray full stops into v2's text.
const LENGTH_REWARD: &str = "0.25";
/// A 28 s segment is about 364 audio tokens, more than sherpa-onnx's default 512-token budget
/// leaves room for with the text.
const QWEN3_ASR_MAX_TOTAL_TOKENS: i32 = 1024;
const QWEN3_ASR_MAX_NEW_TOKENS: i32 = 256;

#[derive(Default)]
pub struct SherpaAsrEngine {
    loaded: Option<LoadedModel>,
}

struct LoadedModel {
    id: ModelId,
    recognizer: OfflineRecognizer,
    /// Set for transducers, which can favour phrases.
    word_pieces: Option<WordPieces>,
}

impl AsrEngine for SherpaAsrEngine {
    fn loaded_model_id(&self) -> Option<&ModelId> {
        self.loaded.as_ref().map(|model| &model.id)
    }

    fn load(&mut self, model: &ResolvedModel) -> Result<(), AsrError> {
        let recognizer =
            OfflineRecognizer::create(&recognizer_config(model)?).ok_or(AsrError::LoadFailed)?;
        let word_pieces = match &model.definition.layout {
            ModelLayout::Transducer { tokens, .. } => {
                Some(WordPieces::read(&model.root.join(tokens)).map_err(|_| AsrError::LoadFailed)?)
            }
            _ => None,
        };
        self.loaded = Some(LoadedModel {
            id: model.definition.id.clone(),
            recognizer,
            word_pieces,
        });
        Ok(())
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        vocabulary: &[VocabularyReplacement],
    ) -> Result<String, AsrError> {
        let LoadedModel {
            recognizer,
            word_pieces,
            ..
        } = self.loaded.as_ref().ok_or(AsrError::TranscriptionFailed)?;
        let stream = match word_pieces {
            Some(pieces) => {
                let stream = recognizer.create_stream_with_hotwords(&pieces.hotwords(vocabulary));
                stream.set_option("length_reward", LENGTH_REWARD);
                stream
            }
            None => recognizer.create_stream(),
        };
        stream.accept_waveform(TARGET_SAMPLE_RATE.cast_signed(), samples);
        recognizer.decode(&stream);
        Ok(stream
            .get_result()
            .ok_or(AsrError::TranscriptionFailed)?
            .text)
    }

    fn unload(&mut self) {
        self.loaded = None;
    }
}

fn recognizer_config(model: &ResolvedModel) -> Result<OfflineRecognizerConfig, AsrError> {
    let path = |artifact: &str| artifact_path(&model.root, artifact);
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.num_threads = THREAD_COUNT;
    config.model_config.provider = Some("cpu".to_owned());
    config.decoding_method = Some(GREEDY_SEARCH.to_owned());
    match &model.definition.layout {
        ModelLayout::Transducer {
            encoder,
            decoder,
            joiner,
            tokens,
        } => {
            config.model_config.tokens = Some(path(tokens)?);
            config.model_config.transducer = OfflineTransducerModelConfig {
                encoder: Some(path(encoder)?),
                decoder: Some(path(decoder)?),
                joiner: Some(path(joiner)?),
            };
            config.model_config.model_type = Some("nemo_transducer".to_owned());
            config.decoding_method = Some(BEAM_SEARCH.to_owned());
            config.hotwords_score = HOTWORDS_SCORE;
            config.feat_config.sample_rate = TARGET_SAMPLE_RATE.cast_signed();
            config.feat_config.feature_dim = TRANSDUCER_FEATURE_DIM;
        }
        ModelLayout::Whisper {
            encoder,
            decoder,
            tokens,
        } => {
            config.model_config.tokens = Some(path(tokens)?);
            config.model_config.whisper = OfflineWhisperModelConfig {
                encoder: Some(path(encoder)?),
                decoder: Some(path(decoder)?),
                // Empty detects the spoken language.
                language: Some(String::new()),
                task: Some("transcribe".to_owned()),
                tail_paddings: 0,
                enable_token_timestamps: false,
                enable_segment_timestamps: false,
            };
        }
        ModelLayout::SenseVoice {
            model: network,
            tokens,
        } => {
            config.model_config.tokens = Some(path(tokens)?);
            config.model_config.sense_voice = OfflineSenseVoiceModelConfig {
                model: Some(path(network)?),
                language: Some("auto".to_owned()),
                // Inverse text normalization: punctuation and digits.
                use_itn: true,
            };
        }
        ModelLayout::Qwen3Asr {
            conv_frontend,
            encoder,
            decoder,
            vocab,
            ..
        } => {
            let tokenizer_dir = Path::new(vocab).parent().ok_or(AsrError::LoadFailed)?;
            config.model_config.qwen3_asr = OfflineQwen3ASRModelConfig {
                conv_frontend: Some(path(conv_frontend)?),
                encoder: Some(path(encoder)?),
                decoder: Some(path(decoder)?),
                tokenizer: Some(artifact_path(&model.root, tokenizer_dir)?),
                max_total_len: QWEN3_ASR_MAX_TOTAL_TOKENS,
                max_new_tokens: QWEN3_ASR_MAX_NEW_TOKENS,
                ..OfflineQwen3ASRModelConfig::default()
            };
        }
        ModelLayout::CohereTranscribe {
            encoder,
            decoder,
            tokens,
        } => {
            config.model_config.tokens = Some(path(tokens)?);
            config.model_config.cohere_transcribe = OfflineCohereTranscribeModelConfig {
                encoder: Some(path(encoder)?),
                decoder: Some(path(decoder)?),
                language: Some("auto".to_owned()),
                // This model ignores both; sherpa-onnx warns when they are off.
                use_punct: true,
                use_itn: true,
            };
        }
        ModelLayout::Gguf { .. } => return Err(AsrError::LoadFailed),
    }
    Ok(config)
}

fn artifact_path(root: &Path, artifact: impl AsRef<Path>) -> Result<String, AsrError> {
    sherpa_path(&root.join(artifact))
        .map(str::to_owned)
        .ok_or(AsrError::LoadFailed)
}

/// sherpa-onnx takes paths as C strings, so only UTF-8 without NUL can reach it.
pub(crate) fn sherpa_path(path: &Path) -> Option<&str> {
    path.to_str().filter(|path| !path.contains('\0'))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use whispernow_core::ResolvedModel;
    use whispernow_domain::ModelRegistry;

    use super::recognizer_config;

    fn path_in(id: &str, file: &str) -> String {
        PathBuf::from("/models")
            .join(id)
            .join(file)
            .to_string_lossy()
            .into_owned()
    }

    fn model(id: &str) -> ResolvedModel {
        ResolvedModel {
            definition: ModelRegistry::builtin().get(id).expect("model").clone(),
            root: PathBuf::from("/models").join(id),
        }
    }

    #[test]
    fn speech_model_files_reach_the_matching_config() {
        let transducer = recognizer_config(&model("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16"))
            .expect("transducer config");
        assert_eq!(
            transducer.model_config.transducer.joiner.as_deref(),
            Some(
                path_in(
                    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16",
                    "joiner.fp16.onnx"
                )
                .as_str()
            )
        );

        let whisper =
            recognizer_config(&model("sherpa-onnx-whisper-turbo")).expect("whisper config");
        assert_eq!(
            whisper.model_config.whisper.encoder.as_deref(),
            Some(path_in("sherpa-onnx-whisper-turbo", "turbo-encoder.int8.onnx").as_str())
        );

        let qwen3 = recognizer_config(&model("sherpa-onnx-qwen3-asr-0.6b-int8-2026-03-25"))
            .expect("qwen3 config");
        assert_eq!(
            qwen3.model_config.qwen3_asr.tokenizer.as_deref(),
            Some(path_in("sherpa-onnx-qwen3-asr-0.6b-int8-2026-03-25", "tokenizer").as_str())
        );

        let cohere = recognizer_config(&model("sherpa-onnx-cohere-transcribe-2.0-nano-int8"))
            .expect("cohere config");
        assert_eq!(
            cohere.model_config.cohere_transcribe.decoder.as_deref(),
            Some(
                path_in(
                    "sherpa-onnx-cohere-transcribe-2.0-nano-int8",
                    "cohere-decoder.int8.onnx"
                )
                .as_str()
            )
        );

        let sense_voice = recognizer_config(&model(
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        ))
        .expect("sense voice config");
        assert_eq!(
            sense_voice.model_config.sense_voice.model.as_deref(),
            Some(
                path_in(
                    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
                    "model.int8.onnx"
                )
                .as_str()
            )
        );
    }
}
