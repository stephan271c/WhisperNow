# Bundled native dependencies

WhisperNow uses the official `sherpa-onnx` 2.0.4 Rust crate and compiles its static CPU
libraries from upstream commit `9992167`, because the 2.0.4 libraries cannot run Cohere
Transcribe 2.0. `vendor/sherpa-onnx-sys` is the crate's FFI layer with two changes: its build
script compiles that commit, and it matches the commit's voice-detection struct.

The native code is linked into the application executable; installers must not contain a separate
sherpa-onnx or ONNX Runtime shared library and installed binaries must not require a development
library path.

The first build needs Git, CMake 3.15 or later, a C++ compiler and network access, and takes
several minutes. The result stays in `target/sherpa-onnx-prebuilt`, shared by all profiles, and
is compiled again only when the commit, the target or the CMake options change. Setting
`SHERPA_ONNX_LIB_DIR` links the libraries in that directory instead, and `CMAKE` names a CMake
that is not on `PATH`. The CI and release workflows build the same way and cache the result per
runner image.

`native-allowlist.json` pins the commit and, under `source_archives`, the SHA-256 of each archive
upstream's CMake files download. ONNX Runtime is the only one that arrives compiled, with a
separate archive for each platform. CMake rejects an archive that does not match upstream's
hash. The build script also records what it compiled and downloaded, and
`scripts/check_native_dependencies.py` compares that record with the allowlist in CI and before
a release build.

To move to another commit, change `REVISION` in the crate's `build.rs`, update the allowlist to
the archives in that commit's `cmake/` files, and compare its `sherpa-onnx/c-api/c-api.h` with
the crate's structs.

Once a sherpa-onnx crate newer than 2.0.4 includes both Cohere Transcribe 2.0 and the
`fire_red_vad` field, delete `vendor/sherpa-onnx-sys` and its `[patch.crates-io]` entry, the
workflows' sherpa-onnx cache steps, and the check of the compiled source.

The static link set contains sherpa-onnx, ONNX Runtime, kaldi-decoder,
kaldi-hmm-gmm, kaldi-native-fbank, kaldi-native-io, OpenFst/kaldifst, KissFFT,
utf8proc and simple-sentencepiece. `native-allowlist.json` lists their versions
and licenses.

`native-licenses/` contains the exact hash-pinned license snapshots named by
the allowlist. The same check fails if any license byte differs, and every installer
carries them in its `licenses/` folder.

## llama.cpp (the local cleanup model)

AI cleanup's **Local cleanup model** provider runs in process on llama.cpp b12893's
public C API (`llama.h`). Nothing is compiled: the app opens the official release's
shared libraries at run time, from the resources' `llama/` directory (on macOS, the
bundle's `Contents/Frameworks/`, where they are signed with the app).
`native-allowlist.json` pins, under `shared_libraries.llama`, each platform's release
archive (name, bytes, SHA-256, URL) and every file taken from it, renamed to the name
the loader opens (the library's soname). `scripts/stage_llama.py` downloads and
verifies the archive and extracts exactly those files; CI checks the installed
payload against the same pins with `--verify`.

| Platform | Archive | Backends | Files | Unpacked | xz -6 |
| --- | --- | --- | --- | --- | --- |
| Linux x86_64 | `ubuntu-vulkan-x64.tar.gz` | Vulkan, CPU (13 CPU variants, best one chosen at run time) | 18 | 74.8 MB | 8.3 MB |
| Windows x86_64 | `win-vulkan-x64.zip` | Vulkan, CPU (13 CPU variants), with LLVM `libomp.dll` | 19 | 75.3 MB | 8.5 MB |
| macOS arm64 | `macos-arm64.tar.gz` | Metal, CPU (Accelerate BLAS) | 7 | 12.5 MB | 1.9 MB |
| macOS x86_64 | `macos-x64.tar.gz` | CPU (Accelerate BLAS) | 6 | 7.3 MB | 2.0 MB |

Packages grow by roughly the compressed size: about 8.5 MB with xz or LZMA (deb, rpm,
NSIS), about 24 MB with gzip-class compression (AppImage), and 2–3 MB on macOS.
Nothing is compiled, so builds take no longer; staging downloads one 13–40 MB archive.
The Vulkan backend accounts for about 47 MB on Linux and Windows. It loads only where
a Vulkan loader (`libvulkan.so.1`, `vulkan-1.dll`) exists; without one, or without a
usable GPU, the model runs on the CPU. It goes to the first GPU that takes it, discrete
before integrated and the one with the most memory first; AI cleanup's Use GPU switch
keeps it on the CPU. The AppImage leaves the Vulkan loader and `libwayland-client` to the
host (`LINUXDEPLOY_EXCLUDED_LIBRARIES` in the release workflow): copies from the build
machine can keep a newer distribution's Vulkan driver or Mesa from loading.
On macOS, `libggml` links its RPC backend, so that library ships
too, unused. Linux needs the system's GCC OpenMP runtime (`libgomp1`, a package
dependency). If the libraries cannot load, AI cleanup reports the provider unavailable
and keeps the deterministic text.

The Windows libraries import the Microsoft Visual C++ 2015–2022 runtime (`msvcp140.dll`,
`vcruntime140.dll`, `vcruntime140_1.dll`), which a fresh Windows does not have. The
installer carries those three in `llama/`, where the libraries' dependencies resolve
(the engine opens them with `LOAD_WITH_ALTERED_SEARCH_PATH`), copied from the release
build's Visual Studio redistributable directory, as the Visual Studio license allows
for its Distributable Code. The allowlist names them under `msvc_runtime`; CI checks that
they carry Microsoft's Authenticode signature, and `scripts/check_windows_imports.py`
checks that every DLL the installed payload imports is beside its importer or part of
Windows. `whispernow-desktop.exe` itself links the runtime statically (`cargo tauri
build` sets `STATIC_VCRUNTIME`).

llama.cpp and ggml are MIT (`llama.cpp-MIT.txt`, the release's `LICENSE`); the LLVM
OpenMP runtime shipped on Windows is Apache-2.0 WITH LLVM-exception
(`llvm-openmp-Apache-2.0-WITH-LLVM-exception.txt`, the release's
`LICENSE-LLVM-OpenMP`). Both are in the installers' `licenses/` folder.

The cleanup models' weights, like the ASR models', are not installer resources. The
LFM2.5-1.2B-Base, LFM3-1.7B-Base and LFM2.5-2.6B-Base fine-tunes are under the LFM Open
License v1.0 (`lfm-open-license-v1.0.txt`), the Qwen3.5-4B-Base fine-tune under Apache-2.0
(`Apache-2.0.txt`), and the Nemotron Bolt E4B fine-tune under OpenMDW-1.1
(`openmdw-1.1.txt`) on a Gemma 4 base under Apache-2.0.

## Model weights

The ASR model weights are not installer resources. The application downloads a
model from the pinned registry only after an explicit user action and verifies
its declared size and SHA-256 digest before installation.

The installer does include the 643,854-byte Silero VAD v4 model used only for
in-process voice-activity segmentation. `resources/vad/manifest.json` pins its official
sherpa-onnx release URL, SHA-256, MIT license snapshot, and provenance. CI checks
the model's size and SHA-256 in the source tree and in every extracted package.

CI inspects each installed or extracted candidate and rejects packaged
`sherpa-onnx`/`onnxruntime` shared libraries, unresolved native dependencies,
absolute developer paths, missing VAD resources, or a candidate that cannot
start on a clean runner.
