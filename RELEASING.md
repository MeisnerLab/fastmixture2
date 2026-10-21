# Releases

Publishing uses PyPI trusted publishing for `MeisnerLab/fastmixture2`, workflow
`release.yml`, environment `pypi`. The GitHub environment must allow `v*` tags.
No API token is needed.

1. Set the package version in `fastmixture2/__init__.py`, then commit and push.
2. Wait for CI to pass. Run `cuda.yml` on that exact commit and wait for success.
3. Run `release.yml` manually to check the source archive and all portable
   wheels. Manual runs build and test without publishing.
4. Publish a GitHub release with tag `vVERSION` pointing to the validated commit.
   The tag must match the package version, for example `v2.0.4`.

The release workflow checks CUDA validation, builds and tests wheels for
Python 3.11–3.14 on Linux (glibc) and macOS 14 or newer, and publishes the source
archive and wheels to PyPI. Both platforms cover x86-64 and ARM64. Alpine/musl
wheels are excluded.

After publishing, check a clean environment. Replace `VERSION` with the release version:

```bash
python -m pip install --only-binary=fastmixture2 "fastmixture2==VERSION"
fastmixture2 --version
```

Published versions cannot be replaced. Bump the version for a corrected release.
