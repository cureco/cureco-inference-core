# Package publishing

The Python package is `cureco-inference-core`; the NuGet package is
`Cureco.Inference.Core`. Both include the shared native inference runtime.

| Registry | Workflow | GitHub environment |
| --- | --- | --- |
| PyPI | `publish-pypi.yml` | `pypi` |
| TestPyPI | `publish-testpypi.yml` | `testpypi` |
| NuGet.org | `publish-nuget.yml` | `nuget` |
| TestNuGet (int.nugettest.org) | `publish-testnuget.yml` | `testnuget` |

Configure a Trusted Publisher on each registry with the exact repository,
workflow filename, and environment above. NuGet workflows read the registry
profile name from the `NUGET_USER` and `TESTNUGET_USER` GitHub Actions variables,
respectively. Long-lived API keys are not required.

PyPI receives the Windows x64 wheel (CPU and DirectX 12 GPUs) and the Linux x64
CPU wheel. TestPyPI receives the Windows x64 wheel. The Linux CUDA wheel
`cureco-inference-core-gpu` exceeds the PyPI file size limit and is distributed
only as a GitHub Release asset.

Each version is one commit on `main` that updates the version in all of these files:

- `sdk/python/pyproject.toml`
- `sdk/native/CMakeLists.txt`
- `sdk/csharp/Cureco.Inference/Cureco.Inference.csproj`
- the references to `Cureco.Inference.Core` in
  `sdk/csharp/Cureco.Inference.Tests/Cureco.Inference.Tests.csproj`,
  `examples/csharp/minimal/Minimal.csproj` and
  `examples/csharp/inference-app/src/InferenceApp.csproj`
- the app version in `examples/csharp/inference-app/src/InferenceApp.csproj` and
  `examples/csharp/inference-app/installer/InferenceApp.iss`
- the installation examples in `docs/sdk/python.md` and `docs/sdk/csharp.md`

The same commit adds the changes to `CHANGELOG.md` and the release notes in
`.github/release-notes/v<version>.md`.

`release.yml` then builds and tests every package and keeps the assets,
`SHA256SUMS.txt` and `release-catalog.json` in a draft GitHub Release. Every
push to `main` before the version is published replaces the draft, so review the
assets of the latest draft. After publication, raise the version before the next
push to `main`.

Download the draft and find the commit it was built from:

```sh
gh release download v<version> --dir release
cd release
sha256sum -c SHA256SUMS.txt
gh release view v<version> --json targetCommitish --jq .targetCommitish
```

After the review, push an annotated tag on the commit the draft was built from.
Its message must contain the line `SHA256SUMS.txt: <sha256>` with the SHA-256 of
the reviewed `SHA256SUMS.txt` in lowercase, as `sha256sum` prints it (in
PowerShell: `(Get-FileHash SHA256SUMS.txt).Hash.ToLower()`):

```sh
sha256sum SHA256SUMS.txt
git tag -a v<version> <commit> -m "SHA256SUMS.txt: <sha256>"
git push origin v<version>
```

`release.yml` checks the files in the draft against that value, publishes the
release, and starts the PyPI and NuGet workflows. It stops if any file differs,
if the tag is on another commit than the draft, or if the tag and the version in
`sdk/python/pyproject.toml` differ.

Always publish stable releases with the tag. Publishing the draft by hand also
starts the PyPI and NuGet workflows, but skips the check against the reviewed
SHA-256.

The four registry workflows can also be started by hand with the tag of a
published release. The TestPyPI and TestNuGet workflows also start when a GitHub
release marked as a prerelease is published. The `verify_only` option checks the package without uploading
it. In the PyPI and TestPyPI workflows, `auth_only` checks the Trusted Publisher
setup without uploading. A published release must contain the artifacts and
`SHA256SUMS.txt` required by the selected workflow; package versions and the tag
must agree.

The TestNuGet workflow verifies the released `.nupkg`, publishes only to
`https://apiint.nugettest.org/v3/index.json`, then downloads the exact version
from that registry and runs the C# inference test with an empty package cache.
Package source mapping prevents the SDK from resolving from production NuGet
during this check. Other dependencies are resolved from NuGet.org.

Registry publication can complete before the package becomes downloadable.
The NuGet.org, TestNuGet and TestPyPI workflows end with an installation check,
which retries while indexing completes. If indexing outlasts the retry window,
rerun the failed installation job, not the successful publish job. A published
package version cannot be replaced; to fix a package, release a new version.
