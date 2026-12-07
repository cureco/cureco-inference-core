"""Collect reviewed build artifacts into flat release assets with checksums and a catalog."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

NAMES = {
    'InferenceApp-win-x64-unsigned.zip': ('app', 'Inference ZIP（署名なし）', 'win-x64'),
    'NativeSDK-win-x64.zip': ('native', 'C / C++ Native SDK', 'win-x64'),
    'NativeSDK-linux-x64.zip': ('native', 'C / C++ Native SDK', 'linux-x64'),
    'NativeSDK-linux-x64-gpu.zip': ('native', 'C / C++ Native SDK（CUDA）', 'linux-x64-gpu'),
    'cureco-inference-source.zip': ('samples', 'サンプル・ドキュメント付きソース', 'source'),
}


def describe(name):
    if name in NAMES:
        return NAMES[name]
    if name.endswith('.nupkg'):
        return 'dotnet', 'C# SDK NuGet', 'win-x64'
    if name.endswith('win_amd64.whl'):
        return 'python', 'Python SDK wheel', 'win-x64'
    if name.startswith('cureco_inference_core_gpu-'):
        return 'python', 'Python SDK wheel（CUDA）', 'linux-x64-gpu'
    if name.endswith('manylinux_2_28_x86_64.whl'):
        return 'python', 'Python SDK wheel', 'linux-x64'
    raise SystemExit(f'Unexpected release asset: {name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--repository', required=True)
    args = parser.parse_args()
    version = args.tag.removeprefix('v')
    args.output.mkdir(parents=True, exist_ok=True)
    for file in sorted(args.input.rglob('*')):
        if not file.is_file() or file.suffix not in ('.zip', '.whl', '.nupkg'):
            continue
        # The Windows native runtime is uploaded as sdk/native/runtime.zip.
        name = 'NativeSDK-win-x64.zip' if file.name == 'runtime.zip' else file.name
        if (args.output / name).exists():
            raise SystemExit(f'Duplicate release asset: {name}')
        shutil.copy2(file, args.output / name)
    artifacts, sums = [], []
    for file in sorted(args.output.iterdir()):
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        sums.append(f'{digest}  {file.name}')
        kind, title, target = describe(file.name)
        if kind in ('python', 'dotnet') and version not in file.name:
            raise SystemExit(f'{file.name} does not match {args.tag}')
        entry = dict(kind=kind, name=title, target=target, version=version,
                     url=f'https://github.com/{args.repository}/releases/download/{args.tag}/{file.name}',
                     sha256=digest)
        if kind == 'app':
            entry['signature'] = 'unsigned'
        artifacts.append(entry)
    for required in ('app', 'native', 'python', 'dotnet', 'samples'):
        if not any(a['kind'] == required for a in artifacts):
            raise SystemExit(f'Missing {required} asset')
    (args.output / 'release-catalog.json').write_text(
        json.dumps(dict(schema_version=1, channel='stable', artifacts=artifacts), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    (args.output / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n')
    print('\n'.join(sums))


if __name__ == '__main__':
    main()
