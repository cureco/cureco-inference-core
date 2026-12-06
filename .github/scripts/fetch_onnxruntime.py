"""Lay out an official ONNX Runtime NuGet package as an SDK folder for the native build.

Output: include/, lib/ (shared libraries and import library), LICENSE and
ThirdPartyNotices.txt, plus notices/ for any extra runtime such as DirectML.
NuGet is used because one package carries the same headers and libraries for
every platform, including the DirectML and CUDA builds.
"""
import argparse
import importlib.util
import io
import os
import urllib.request
import zipfile
from pathlib import Path

FEED = "https://api.nuget.org/v3-flatcontainer"


def download(package, version):
    package = package.lower()
    url = f"{FEED}/{package}/{version}/{package}.{version}.nupkg"
    with urllib.request.urlopen(url, timeout=600) as response:
        return zipfile.ZipFile(io.BytesIO(response.read()))


def extract(archive, prefix, target):
    target.mkdir(parents=True, exist_ok=True)
    found = False
    for name in archive.namelist():
        if name.startswith(prefix) and not name.endswith("/") and "/" not in name[len(prefix):]:
            (target / Path(name).name).write_bytes(archive.read(name))
            found = True
    return found


def link_sonames(lib):
    """NuGet ships libonnxruntime.so without its SONAME link; the linker needs it."""
    spec = importlib.util.spec_from_file_location(
        "package", Path(__file__).resolve().parents[2] / "sdk" / "native" / "package.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    for source in list(lib.glob("*.so*")):
        soname = package.elf_soname(source)
        if soname and soname != source.name and not (lib / soname).exists():
            os.symlink(source.name, lib / soname)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, help="e.g. Microsoft.ML.OnnxRuntime.DirectML")
    parser.add_argument("--version", required=True)
    parser.add_argument("--rid", required=True, choices=["win-x64", "linux-x64", "linux-arm64"])
    parser.add_argument("--directml-version", help="Also bundle DirectML.dll from Microsoft.AI.DirectML")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh directory")
    ort = download(args.package, args.version)
    if not any(extract(ort, p, args.output / "include")
               for p in ("build/native/include/", "buildTransitive/native/include/")):
        raise SystemExit("Package has no native headers")
    if not extract(ort, f"runtimes/{args.rid}/native/", args.output / "lib"):
        raise SystemExit(f"Package has no {args.rid} runtime")
    if args.rid.startswith("linux-"):
        link_sonames(args.output / "lib")
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        source = next((n for n in ort.namelist() if n in (name, name + ".txt")), None)
        if not source:
            raise SystemExit(f"Package is missing {name}")
        (args.output / name).write_bytes(ort.read(source))
    if args.directml_version:
        dml = download("Microsoft.AI.DirectML", args.directml_version)
        (args.output / "lib" / "DirectML.dll").write_bytes(dml.read("bin/x64-win/DirectML.dll"))
        notices = args.output / "notices"
        notices.mkdir()
        (notices / "DirectML-LICENSE.txt").write_bytes(dml.read("LICENSE.txt"))
        (notices / "DirectML-ThirdPartyNotices.txt").write_bytes(dml.read("ThirdPartyNotices.txt"))
    print(args.output)


if __name__ == "__main__":
    main()
