# Releases

PyPI trusts `MeisnerLab/fastmixture2`, workflow `release.yml`, environment
`pypi`. Configure this as a pending GitHub publisher on PyPI before the first
release. No API token is needed. The GitHub environment allows only `v*` tags.

1. Set the package version in `fastmixture2/__init__.py`, then commit and push.
2. Wait for CI to pass. Run `cuda.yml` on that exact commit and wait for success.
3. Run `release.yml` manually to check the source archive and all portable
   wheels. Manual runs build and test without publishing.
4. Publish a GitHub release with tag `vVERSION` pointing to the validated commit.
   The tag must match the package version, for example `v2.0.3`.

The release workflow checks CUDA validation, builds and tests wheels for
Python 3.11–3.14 on Linux (glibc) and macOS 14 or newer, and publishes the source
archive and wheels to PyPI. Both platforms cover x86-64 and ARM64. Alpine/musl
wheels are excluded.

After publishing, check a clean environment:

```bash
python -m pip install --only-binary=fastmixture2 fastmixture2
fastmixture2 --version
```

The first successful upload creates the PyPI project and activates its pending
publisher. Later releases use the same setup. Once uploaded, a PyPI version
cannot be replaced. Bump the version for a corrected release.
