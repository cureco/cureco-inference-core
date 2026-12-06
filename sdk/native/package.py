"""Package an installed native SDK. Does not publish or sign."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess


def elf_soname(path):
    """Return the DT_SONAME of a 64-bit little-endian ELF shared library, or None."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        return None
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    for _, kind, _, _, offset, size, link, _, _, entsize in sections:
        if kind != 6:  # SHT_DYNAMIC
            continue
        strtab = sections[link][4]
        for pos in range(offset, offset + size, entsize or 16):
            tag, value = struct.unpack_from("<qQ", data, pos)
            if tag == 14:  # DT_SONAME
                end = data.index(b"\0", strtab + value)
                return data[strtab + value:end].decode()
            if tag == 0:
                break
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--ort-root", type=Path, required=True)
    parser.add_argument("--json-license", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=["win-x64", "linux-x64", "linux-x64-gpu", "linux-arm64"], required=True)
    parser.add_argument("--notice", action="append", default=[], metavar="NAME=PATH",
                        help="Additional license notice for a bundled runtime library")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh directory")
    root = Path(__file__).resolve().parents[2]
    notices = {
        "cureco-LICENSE": root / "LICENSE",
        "onnxruntime-LICENSE": args.ort_root / "LICENSE",
        "onnxruntime-ThirdPartyNotices.txt": args.ort_root / "ThirdPartyNotices.txt",
        "nlohmann-json-LICENSE.MIT": args.json_license,
    }
    for item in args.notice:
        name, _, source = item.partition("=")
        if not name or not source:
            parser.error("--notice expects NAME=PATH")
        notices[name] = Path(source)
    for source in notices.values():
        if not source.is_file():
            parser.error("Required license notice is missing")
    subprocess.run(["cmake", "--install", str(args.build_dir), "--config", "Release", "--prefix", str(args.output.resolve())], check=True)
    runtime = args.output / ("bin" if args.target.startswith("win-") else "lib")
    runtime.mkdir(exist_ok=True)
    for pattern in ("*.dll", "*.so*"):
        for source in (args.ort_root / "lib").glob(pattern):
            if source.is_symlink():
                continue
            # Store shared objects under their SONAME, the name the loader asks for;
            # wheels and ZIPs cannot carry the symlinks of an SDK lib folder.
            name = (elf_soname(source) if ".so" in source.name else None) or source.name
            shutil.copy2(source, runtime / name)
    licenses = args.output / "licenses"
    licenses.mkdir()
    for name, source in notices.items():
        shutil.copy2(source, licenses / name)
    shutil.copy2(Path(__file__).with_name("README.md"), args.output / "README.md")
    names = {p.name.lower() for p in runtime.iterdir()}
    accelerators = [name for name, marker in (("cuda", "providers_cuda"), ("tensorrt", "providers_tensorrt"),
                                              ("directml", "directml.dll"))
                    if any(marker in n for n in names)]
    (args.output / "manifest.json").write_text(json.dumps({
        "abi_version": 1, "target": args.target, "ort_sdk": args.ort_root.name, "accelerators": accelerators
    }, indent=2), encoding="utf-8")
    print(shutil.make_archive(str(args.output), "zip", args.output))

if __name__ == "__main__":
    main()
