"""Fetch and verify ONNX Runtime for the Apple apps and desktop tests."""
import argparse
import hashlib
import platform
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"
PACKAGE = BUILD / "ort.nupkg"
URL = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg"
SIZE = 121402697
SHA512 = ("cdbddeaa42fa8473c6cd9800aecb931fd556754b38a2829324705717a6597d0b"
          "0fbf332875a004bf7bbaf73c2da8abb0509fc33dcf22fae2a8c97333770aab3e")
CHUNK = 4 * 1024 * 1024


def part(start):
    end = min(start + CHUNK, SIZE)
    path = BUILD / f"ort-{start}.part"
    if not path.exists() or path.stat().st_size != end - start:
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors",
                        "--max-time", "180", "-r", f"{start}-{end-1}", URL, "-o", path], check=True)
    if path.stat().st_size != end - start:
        raise ValueError("Incomplete response. Download the .nupkg manually to apps/ios/build/ort.nupkg.")
    return path


def prepare(macos=False):
    BUILD.mkdir(exist_ok=True)
    if not PACKAGE.exists() or PACKAGE.stat().st_size != SIZE:
        with ThreadPoolExecutor(5) as pool:
            parts = list(pool.map(part, range(0, SIZE, CHUNK)))
        with PACKAGE.open("wb") as out:
            for path in parts:
                out.write(path.read_bytes())
                path.unlink()
    if hashlib.sha512(PACKAGE.read_bytes()).hexdigest() != SHA512:
        raise ValueError("Unexpected Microsoft.ML.OnnxRuntime 1.22.0 archive")
    destination = BUILD.parents[1] / "macos" / "build" if macos else BUILD
    with zipfile.ZipFile(PACKAGE) as pkg:
        for name in pkg.namelist():
            if name.startswith("build/native/include/") and name.endswith(".h"):
                target = destination / "include" / Path(name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(pkg.read(name))
        library = destination / "libonnxruntime.1.22.0.dylib"
        if macos:
            with tempfile.TemporaryDirectory() as tmp:
                slices = [pkg.extract(f"runtimes/osx-{a}/native/libonnxruntime.dylib", tmp)
                          for a in ("arm64", "x64")]
                subprocess.run(["xcrun", "lipo", "-create", *slices, "-output", library], check=True)
            print("ONNX Runtime 1.22.0 ready", destination)
            return
        arch = "arm64" if platform.machine() == "arm64" else "x64"
        library.write_bytes(pkg.read(f"runtimes/osx-{arch}/native/libonnxruntime.dylib"))
        framework = pkg.extract("runtimes/ios/native/onnxruntime.xcframework.zip", BUILD)
    subprocess.run(["unzip", "-qo", framework, "-d", BUILD], check=True)
    if not (BUILD / "onnxruntime.xcframework/Info.plist").is_file():
        raise ValueError("Missing iOS framework")
    print("ONNX Runtime 1.22.0 ready", BUILD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macos", action="store_true", help="prepare the universal macOS library")
    prepare(parser.parse_args().macos)
