use std::env;
use std::error::Error;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const REPOSITORY: &str = "https://github.com/k2-fsa/sherpa-onnx.git";
/// The upstream commit the libraries are compiled from. `release/native-allowlist.json` pins the
/// same commit and the archives its CMake files download.
const REVISION: &str = "9992167630b02e43effa8f925330d575740372f9";
const CMAKE_OPTIONS: &[&str] = &[
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DSHERPA_ONNX_ENABLE_BINARY=OFF",
    "-DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF",
    "-DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF",
    "-DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF",
    "-DSHERPA_ONNX_USE_PRE_INSTALLED_ONNXRUNTIME_IF_AVAILABLE=OFF",
];
const CMAKE_NEEDED: &str = "CMake 3.15 or later, on PATH or named by the CMAKE variable";
const SHERPA_ONNX_STATIC_LIBS: &[&str] = &[
    "sherpa-onnx-c-api",
    "sherpa-onnx-core",
    "kaldi-hmm-gmm-core",
    "kaldi-native-io-core",
    "kaldi-decoder-core",
    "sherpa-onnx-kaldifst-core",
    "sherpa-onnx-fstfar",
    "sherpa-onnx-fstlookahead",
    "sherpa-onnx-fstngram",
    "sherpa-onnx-fst",
    "kaldi-native-fbank-core",
    "kissfft-float",
    "onnxruntime",
    "ssentencepiece_core",
    "utf8proc",
];

type DynError = Box<dyn Error>;

fn main() {
    if let Err(err) = try_main() {
        panic!("{err}");
    }
}

fn try_main() -> Result<(), DynError> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SHERPA_ONNX_LIB_DIR");

    if env::var_os("CARGO_FEATURE_SHARED").is_some() {
        return Err("this copy of sherpa-onnx-sys builds only static libraries".into());
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS")?;
    let lib_dir = match env::var_os("SHERPA_ONNX_LIB_DIR").map(PathBuf::from) {
        Some(path) if path.is_dir() => path,
        Some(path) => {
            return Err(format!(
                "SHERPA_ONNX_LIB_DIR does not exist or is not a directory: {}",
                path.display()
            )
            .into());
        }
        None => compiled_libraries(&target_os)?,
    };

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    emit_static_link_directives(&target_os);
    Ok(())
}

/// Compiles the libraries unless an earlier build left the same ones in the target directory.
fn compiled_libraries(target_os: &str) -> Result<PathBuf, DynError> {
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH")?;
    let options = [CMAKE_OPTIONS, platform_options(target_os, &target_arch)?].concat();
    let recipe = format!("{REVISION}\n{}\n", options.join("\n"));

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let root = target_dir(&out_dir).join("sherpa-onnx-prebuilt");
    let target = env::var("TARGET")?;
    let installed = root.join(format!("sherpa-onnx-{}-{target}", &REVISION[..7]));
    // Written last, so it exists only beside a complete set of libraries.
    let stamp = installed.join("recipe.txt");
    println!("cargo:rerun-if-changed={}", stamp.display());

    fs::create_dir_all(&root)?;
    // Cargo's own lock covers one profile, and all profiles share these libraries.
    let lock = File::create(root.join(".lock"))?;
    lock.lock()?;
    if fs::read_to_string(&stamp).is_ok_and(|built| built == recipe) {
        return Ok(installed.join("lib"));
    }

    // Checked before the download, which every failed build would otherwise repeat.
    let mut version = cmake();
    version.arg("--version");
    run(version, CMAKE_NEEDED, "CMake does not run")?;

    // Short names, because MSBuild fails on paths over 260 characters.
    let work = root.join("w");
    let (source, build) = (work.join("s"), work.join("b"));
    for stale in [&work, &installed] {
        if stale.exists() {
            fs::remove_dir_all(stale)?;
        }
    }
    fetch_source(&source)?;
    compile(&source, &build, &installed, &options)?;
    fs::write(
        installed.join("downloads.sha256"),
        downloaded_archives(&build)?,
    )?;
    fs::remove_dir_all(&work)?;
    fs::write(&stamp, recipe)?;
    // Cargo would run this script again if the stamp were newer than this run's start.
    File::options()
        .write(true)
        .open(&stamp)?
        .set_modified(SystemTime::UNIX_EPOCH)?;
    Ok(installed.join("lib"))
}

fn platform_options(
    target_os: &str,
    target_arch: &str,
) -> Result<&'static [&'static str], DynError> {
    Ok(match (target_os, target_arch) {
        // The prebuilt ONNX Runtime uses the old std::string layout. With the compiler's default
        // both libraries define std::regex's scanner, which holds a string but whose symbol does
        // not name the layout; the linker keeps one, and creating a session aborts.
        ("linux", "x86_64") => &["-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0"],
        ("macos", "aarch64") => &["-DCMAKE_OSX_ARCHITECTURES=arm64"],
        ("macos", "x86_64") => &["-DCMAKE_OSX_ARCHITECTURES=x86_64"],
        ("windows", "x86_64") => &["-A", "x64", "-DSHERPA_ONNX_USE_STATIC_CRT=ON"],
        _ => {
            return Err(format!(
                "sherpa-onnx is not set up to compile for {target_os} {target_arch}; set \
                 SHERPA_ONNX_LIB_DIR to a directory that holds its static libraries"
            )
            .into());
        }
    })
}

/// Git checks each object it receives against its hash, so the checkout is exactly `REVISION`.
fn fetch_source(source: &Path) -> Result<(), DynError> {
    fs::create_dir_all(source)?;
    for arguments in [
        &["init", "--quiet"][..],
        &["fetch", "--quiet", "--depth", "1", REPOSITORY, REVISION],
        &["checkout", "--quiet", "FETCH_HEAD"],
    ] {
        let mut git = Command::new("git");
        git.arg("-C").arg(source).args(arguments);
        // Set when Cargo runs from a Git hook; they would point these commands at the
        // repository being committed to.
        for name in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"] {
            git.env_remove(name);
        }
        run(git, "Git, on PATH", "Git could not fetch sherpa-onnx")?;
    }
    Ok(())
}

fn compile(source: &Path, build: &Path, install: &Path, options: &[&str]) -> Result<(), DynError> {
    let mut configure = cmake();
    configure.arg("-S").arg(source).arg("-B").arg(build);
    configure.arg(format!("-DCMAKE_INSTALL_PREFIX={}", install.display()));
    configure.args(options);
    run(
        configure,
        CMAKE_NEEDED,
        "CMake could not configure sherpa-onnx, which needs a C++ compiler (g++ or clang++ on \
         Linux, the Xcode command line tools on macOS, Visual Studio's C++ tools on Windows) \
         and network access for its dependencies",
    )?;

    let mut compile = cmake();
    compile.arg("--build").arg(build);
    compile.args(["--config", "Release", "--target", "install", "--parallel"]);
    compile.arg(env::var("NUM_JOBS")?);
    run(compile, CMAKE_NEEDED, "sherpa-onnx did not compile")
}

/// Lists the SHA-256 of each archive CMake downloaded, for `scripts/check_native_dependencies.py`.
fn downloaded_archives(build: &Path) -> Result<Vec<u8>, DynError> {
    let mut archives = Vec::new();
    for directory in fs::read_dir(build.join("_deps"))? {
        let directory = directory?.file_name();
        let Some(name) = directory.to_str().and_then(|d| d.strip_suffix("-subbuild")) else {
            continue;
        };
        let downloads = format!("_deps/{name}-subbuild/{name}-populate-prefix/src");
        for entry in fs::read_dir(build.join(&downloads))? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                archives.push(format!("{downloads}/{}", entry.file_name().display()));
            }
        }
    }
    archives.sort();
    let mut hash = cmake();
    hash.current_dir(build)
        .args(["-E", "sha256sum"])
        .args(archives);
    let output = hash.output()?;
    if !output.status.success() {
        return Err("CMake could not hash the archives it downloaded".into());
    }
    Ok(output.stdout)
}

fn cmake() -> Command {
    Command::new(env::var_os("CMAKE").unwrap_or_else(|| "cmake".into()))
}

fn run(mut command: Command, needed: &str, failure: &str) -> Result<(), DynError> {
    // Cargo reads directives from this script's stdout.
    let status = match command.stdout(io::stderr()).status() {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(
                format!("sherpa-onnx is compiled from source, which needs {needed}").into(),
            );
        }
        status => status?,
    };
    if !status.success() {
        return Err(format!("{failure}. Its output is above ({status}).").into());
    }
    Ok(())
}

fn emit_static_link_directives(target_os: &str) {
    for lib in SHERPA_ONNX_STATIC_LIBS {
        println!("cargo:rustc-link-lib=static={lib}");
    }

    match target_os {
        "linux" => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
        }
        "macos" => {
            println!("cargo:rustc-link-lib=dylib=c++");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
        _ => {}
    }
}

/// The target directory all profiles share, or `out_dir` if that is not inside it.
fn target_dir(out_dir: &Path) -> &Path {
    let name = env::var_os("CARGO_TARGET_DIR").map_or_else(|| "target".into(), PathBuf::from);
    out_dir
        .ancestors()
        .find(|path| path.ends_with(&name))
        .unwrap_or(out_dir)
}
