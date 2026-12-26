#!/usr/bin/env python3
"""Check the compiled sherpa-onnx libraries and the native license files against the allowlist.

`vendor/sherpa-onnx-sys/build.rs` records the upstream commit it compiled and the SHA-256 of
every archive CMake downloaded for it. Both must be exactly what `native-allowlist.json` pins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parents[1]
DEFAULT_ALLOWLIST = ROOT / "release" / "native-allowlist.json"
DEFAULT_LICENSES = ROOT / "release" / "native-licenses"
TARGETS = {
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "macos-aarch64": "aarch64-apple-darwin",
    "macos-x86_64": "x86_64-apple-darwin",
    "windows-x86_64": "x86_64-pc-windows-msvc",
}
PLATFORMS = tuple(TARGETS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matches_pin(path: Path, pin: dict) -> bool:
    return path.stat().st_size == pin["bytes"] and sha256(path) == pin["sha256"]


def fetch(source: str, destination: Path) -> None:
    with urlopen(source) as response, destination.open("wb") as output:  # noqa: S310
        shutil.copyfileobj(response, output)


def check_compiled_source(libraries: Path, revision: str, archives: list[dict]) -> None:
    compiled = (libraries / "recipe.txt").read_text(encoding="utf-8").splitlines()[0]
    if compiled != revision:
        raise ValueError(f"sherpa-onnx was compiled from {compiled}, not the pinned {revision}")
    record = (libraries / "downloads.sha256").read_text(encoding="utf-8")
    downloaded = dict(line.split(maxsplit=1) for line in record.splitlines())
    pinned = {archive["sha256"]: archive["name"] for archive in archives}
    problems = [f"{downloaded[digest]} is not pinned" for digest in downloaded.keys() - pinned.keys()]
    problems += [f"{pinned[digest]} was not downloaded" for digest in pinned.keys() - downloaded.keys()]
    if problems:
        raise ValueError(f"sherpa-onnx's archives differ from the allowlist: {'; '.join(sorted(problems))}")


def check_license_files(license_files: dict, source: Path) -> None:
    for name, pin in sorted(license_files.items()):
        path = source / name
        if not path.is_file():
            raise ValueError(f"pinned native license file is missing: {name}")
        if not matches_pin(path, pin):
            raise ValueError(f"native license file does not match the allowlist: {name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=PLATFORMS, required=True)
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target")
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--license-dir", type=Path, default=DEFAULT_LICENSES)
    args = parser.parse_args()
    try:
        document = json.loads(args.allowlist.read_text(encoding="utf-8"))
        revision = document["components"]["sherpa-onnx"]["version"]
        name = f"sherpa-onnx-{revision[:7]}-{TARGETS[args.platform]}"
        archives = document["source_archives"]
        check_compiled_source(
            args.target_dir / "sherpa-onnx-prebuilt" / name,
            revision,
            archives["common"] + archives[args.platform],
        )
        check_license_files(document["license_evidence"], args.license_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
