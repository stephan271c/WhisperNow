use std::collections::BTreeSet;

use whispernow_domain::{
    CLEANUP_MODEL_IDS, DEFAULT_CLEANUP_MODEL_ID, InvalidModelId, ModelBenchmark, ModelFamily,
    ModelId, ModelRegistry, ModelSource, RemoteFile,
};

fn remote_files(source: &ModelSource) -> Vec<&RemoteFile> {
    match source {
        ModelSource::Archive(archive) => vec![archive],
        ModelSource::Files(files) => files.iter().map(|file| &file.remote).collect(),
    }
}

#[test]
fn every_model_has_a_unique_id_and_checked_downloads() {
    let registry = ModelRegistry::builtin();
    let mut ids = BTreeSet::new();
    for model in registry.models() {
        let id = model.id.as_str();
        assert!(ids.insert(id), "{id} is registered twice");
        for remote in remote_files(&model.source) {
            assert_eq!(remote.sha256.len(), 64, "{id}");
            assert!(
                remote.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{id}"
            );
            assert!(remote.size_bytes > 0, "{id}");
        }
    }
    assert!(registry.speech_models().count() > 1);
}

#[test]
fn models_download_the_files_they_need_from_a_pinned_commit() {
    let mut archives = Vec::new();
    for model in ModelRegistry::builtin().models() {
        let id = model.id.as_str();
        let files = match &model.source {
            ModelSource::Files(files) => files,
            ModelSource::Archive(archive) => {
                assert!(archive.url.ends_with(&format!("/{id}.tar.bz2")), "{id}");
                archives.push(id);
                continue;
            }
        };
        let artifacts: Vec<_> = files.iter().map(|file| file.artifact.as_str()).collect();
        assert_eq!(artifacts, model.layout.required_artifacts(), "{id}");
        for file in files {
            let url = &file.remote.url;
            let Some((_, commit)) = url
                .strip_prefix("https://huggingface.co/")
                .and_then(|rest| rest.strip_suffix(&format!("/{}", file.artifact)))
                .and_then(|rest| rest.split_once("/resolve/"))
            else {
                panic!("{id}: {url}");
            };
            assert!(
                commit.len() == 40 && commit.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{id} downloads from {commit}, not a commit"
            );
        }
    }
    assert_eq!(
        archives,
        ["sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"]
    );
}

#[test]
fn speech_models_name_their_languages_and_other_models_none() {
    for model in ModelRegistry::builtin().models() {
        let id = model.id.as_str();
        if model.family().is_speech() {
            assert!(model.languages.iter().any(|tag| tag == "en"), "{id}");
            let mut sorted = model.languages.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted, model.languages, "{id} lists each tag once, sorted");
        } else {
            assert!(model.languages.is_empty(), "{id}");
        }
    }
}

#[test]
fn each_model_has_the_artifacts_its_family_needs() {
    for model in ModelRegistry::builtin().models() {
        let id = model.id.as_str();
        let artifacts = model.layout.required_artifacts();
        let has_artifact = |suffix: &str| artifacts.iter().any(|path| path.ends_with(suffix));
        match model.family() {
            ModelFamily::Transducer => {
                // The id names the precision every network file is in.
                let precision = id
                    .rsplit('-')
                    .find(|part| ["fp16", "int8"].contains(part))
                    .expect("a precision in the id");
                for part in ["encoder", "decoder", "joiner"] {
                    assert!(
                        has_artifact(&format!("{part}.{precision}.onnx")),
                        "{id} {part}"
                    );
                }
                assert!(has_artifact("tokens.txt"), "{id}");
            }
            ModelFamily::Whisper | ModelFamily::CohereTranscribe => {
                for suffix in ["encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"] {
                    assert!(has_artifact(suffix), "{id} {suffix}");
                }
            }
            ModelFamily::SenseVoice => {
                assert!(
                    has_artifact("model.int8.onnx") && has_artifact("tokens.txt"),
                    "{id}"
                );
            }
            ModelFamily::Qwen3Asr => {
                for suffix in [
                    "conv_frontend.onnx",
                    "tokenizer/vocab.json",
                    "tokenizer/merges.txt",
                ] {
                    assert!(has_artifact(suffix), "{id} {suffix}");
                }
            }
            ModelFamily::Cleanup => assert_eq!(artifacts, ["model-Q8_0.gguf"], "{id}"),
        }
    }
}

#[test]
fn cleanup_models_start_with_the_default_and_download_from_their_own_repository() {
    assert_eq!(CLEANUP_MODEL_IDS[0], DEFAULT_CLEANUP_MODEL_ID);
    let registry = ModelRegistry::builtin();
    for id in CLEANUP_MODEL_IDS {
        let model = registry.get(id).expect("registered cleanup model");
        let repository = id
            .strip_suffix("-v1-q8_0")
            .unwrap_or_else(|| panic!("{id} names its revision"));
        let prefix = format!("https://huggingface.co/category271/{repository}/resolve/");
        for remote in remote_files(&model.source) {
            assert!(remote.url.starts_with(&prefix), "{id}: {}", remote.url);
        }
    }
}

#[test]
fn released_cleanup_models_stay_registered() {
    for id in [
        "whispernow-lfm2.5-1.2b-v1-q8_0",
        "whispernow-lfm2.5-2.6b-v1-q8_0",
        "whispernow-qwen3.5-4b-v1-q8_0",
        "whispernow-nemotron-bolt-e4b-v1-q8_0",
        "whispernow-lfm3-1.7b-v1-q8_0",
    ] {
        assert!(CLEANUP_MODEL_IDS.contains(&id), "{id}");
    }
}

#[test]
fn the_default_cleanup_model_is_featured_and_speech_models_are_not() {
    let registry = ModelRegistry::builtin();
    let default = registry.get(DEFAULT_CLEANUP_MODEL_ID).expect("default");
    assert!(default.featured);
    assert!(registry.speech_models().all(|model| !model.featured));
}

#[test]
fn lookup_finds_registered_models_and_rejects_unknown_ones() {
    let registry = ModelRegistry::builtin();

    assert_eq!(
        registry
            .get("sherpa-onnx-whisper-turbo")
            .map(|model| model.id.as_str()),
        Some("sherpa-onnx-whisper-turbo")
    );
    assert!(registry.get("unknown-model").is_none());
}

#[test]
fn identifiers_reject_filesystem_components() {
    for (invalid, error) in [
        ("", InvalidModelId::Empty),
        (".", InvalidModelId::PathComponent),
        ("..", InvalidModelId::PathComponent),
        ("../model", InvalidModelId::Character),
        ("nested/model", InvalidModelId::Character),
        (r"nested\model", InvalidModelId::Character),
        ("C:model", InvalidModelId::Character),
        ("UPPERCASE", InvalidModelId::Character),
        ("model name", InvalidModelId::Character),
    ] {
        assert_eq!(ModelId::new(invalid).err(), Some(error), "ID {invalid:?}");
    }
}

#[test]
fn cleanup_model_accuracy_bars_follow_their_measured_errors() {
    let registry = ModelRegistry::builtin();
    let bars = CLEANUP_MODEL_IDS.map(|id| {
        let model = registry.get(id).expect("registered cleanup model");
        let Some(ModelBenchmark::Cleanup(benchmark)) = model.benchmark else {
            panic!("{id} is measured");
        };
        benchmark.accuracy().get()
    });
    assert_eq!(bars, [3, 2, 3, 4, 5]);
}

#[test]
fn every_model_is_measured_for_its_family() {
    for model in ModelRegistry::builtin().models() {
        let measured = match model.benchmark {
            Some(ModelBenchmark::Speech(_)) => model.family().is_speech(),
            Some(ModelBenchmark::Cleanup(_)) => model.family() == ModelFamily::Cleanup,
            None => false,
        };
        assert!(measured, "{}", model.id);
    }
}
