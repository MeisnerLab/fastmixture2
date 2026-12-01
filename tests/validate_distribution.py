"""Validate the package and test files in built fastmixture2 distributions."""

__author__ = "Jonas Meisner"

import argparse
import ast
import configparser
import re
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

_ROOT = Path(__file__).resolve().parents[1]
_PKG_FILES = {
    "fastmixture2/__init__.py",
    "fastmixture2/defaults.py",
    "fastmixture2/em.pyx",
    "fastmixture2/fastmixture2.py",
    "fastmixture2/functions.py",
    "fastmixture2/gpu.py",
    "fastmixture2/kernels.py",
    "fastmixture2/main.py",
    "fastmixture2/math.pxd",
    "fastmixture2/packed.pxd",
    "fastmixture2/plink.py",
    "fastmixture2/shared.pyx",
    "fastmixture2/sqp.pyx",
    "fastmixture2/svd.pyx",
    "fastmixture2/utils.py",
}
_EXTENSIONS = {"em", "shared", "sqp", "svd"}
_EXT_RE = re.compile(r"fastmixture2/(em|shared|sqp|svd)(?:\.[A-Za-z0-9_-]+)*\.so")
_LIB_RE = re.compile(
    r"(?:fastmixture2\.libs/lib[^/]+\.so(?:\.\d+)*|fastmixture2/\.dylibs/lib[^/]+\.dylib)"
)
_OPENMP_PREFIXES = ("libgomp", "libomp")
_SOURCE_FILES = {"LICENSE", "MANIFEST.in", "README.md", "PKG-INFO", "pyproject.toml", "setup.py"}


### Load expected runtime and optional dependencies from pyproject.toml
def _expectedRequires():
    with open(_ROOT / "pyproject.toml", "rb") as src:
        project = tomllib.load(src)["project"]
    deps = list(project.get("dependencies", ()))
    for extra, items in project.get("optional-dependencies", {}).items():
        deps.extend(f'{item}; extra == "{extra}"' for item in items)
    return sorted(dep.replace("'", '"') for dep in deps)


### Reject absolute, backslash, or parent-traversing archive paths
def _checkPath(name, kind):
    parts = name.rstrip("/").split("/")
    if "\\" in name or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid {kind} path: {name}")


### Check package identity against the version stored in the distribution
def _validateMetadata(source, metadata):
    tree = ast.parse(source)
    versions = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        )
    ]
    meta = Parser().parsestr(metadata)
    if len(versions) != 1 or meta.get_all("Version") != versions:
        raise ValueError("Distribution and package versions differ")
    if meta.get_all("Name") != ["fastmixture2"]:
        raise ValueError("Distribution name must be fastmixture2")
    if meta.get_all("License-Expression") != ["GPL-3.0-only"]:
        raise ValueError("Distribution license expression must be GPL-3.0-only")
    urls = meta.get_all("Project-URL", [])
    if "Source, https://github.com/MeisnerLab/fastmixture2" not in urls:
        raise ValueError("Distribution source must point to MeisnerLab/fastmixture2")
    deps = sorted(dep.replace("'", '"') for dep in meta.get_all("Requires-Dist", []))
    if deps != _expectedRequires():
        raise ValueError("Distribution dependencies do not match pyproject.toml")
    return versions[0]


### Check wheel contents, bundled OpenMP libraries, and the public command
def _validateWheel(path, bundled=False, check_tree=False):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            _checkPath(name, "wheel")
        files = {name for name in archive.namelist() if not name.endswith("/")}
        libs = {name for name in files if _LIB_RE.fullmatch(name)}
        package = {name for name in files if name.startswith("fastmixture2/")}
        extensions = {name: _EXT_RE.fullmatch(name) for name in package}
        extensions = {name: match.group(1) for name, match in extensions.items() if match}
        missing = _PKG_FILES - package
        extra = package - _PKG_FILES - extensions.keys() - libs
        if missing or extra or sorted(extensions.values()) != sorted(_EXTENSIONS):
            raise ValueError(
                f"Invalid wheel package files, missing: {sorted(missing)}, "
                f"unexpected: {sorted(extra)}, native extensions: {sorted(extensions.values())}"
            )
        if bundled and not any(Path(name).name.startswith(_OPENMP_PREFIXES) for name in libs):
            raise ValueError("Missing bundled OpenMP runtime library")

        roots = {name.split("/", 1)[0] for name in files - libs}
        info = {name for name in roots if name.endswith(".dist-info")}
        if len(info) != 1 or roots != {"fastmixture2"} | info:
            raise ValueError(f"Unexpected wheel roots: {sorted(roots)}")
        info = info.pop()
        req_meta = {f"{info}/METADATA", f"{info}/entry_points.txt", f"{info}/licenses/LICENSE"}
        miss_meta = req_meta - files
        if miss_meta:
            raise ValueError(f"Missing wheel metadata files: {sorted(miss_meta)}")
        version = _validateMetadata(
            archive.read("fastmixture2/__init__.py").decode(),
            archive.read(f"{info}/METADATA").decode(),
        )
        if info != f"fastmixture2-{version}.dist-info" or not path.name.startswith(
            f"fastmixture2-{version}-"
        ):
            raise ValueError("Wheel filename and package versions differ")
        entries = configparser.ConfigParser()
        entries.read_string(archive.read(f"{info}/entry_points.txt").decode())
        if dict(entries["console_scripts"]) != {"fastmixture2": "fastmixture2.main:main"}:
            raise ValueError("Unexpected wheel command entry points")
        if check_tree:
            for name in sorted(_PKG_FILES):
                if archive.read(name) != (_ROOT / name).read_bytes():
                    raise ValueError(f"Wheel file differs from checkout: {name}")
            if archive.read(f"{info}/licenses/LICENSE") != (_ROOT / "LICENSE").read_bytes():
                raise ValueError("Wheel license differs from checkout")


### Check that a source archive includes tests without local artifacts
def _validateSource(path, check_tree=False):
    with tarfile.open(path, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        for member in members:
            _checkPath(member.name, "source")
        roots = {PurePosixPath(member.name).parts[0] for member in members}
        if len(roots) != 1:
            raise ValueError("Source archive must have one root directory")
        root = roots.pop()
        files = {member.name.removeprefix(root + "/") for member in members}
        tests = {f"tests/{p.name}" for p in Path(__file__).parent.glob("*.py")}
        missing = (_PKG_FILES | _SOURCE_FILES | tests) - files
        allowed = _PKG_FILES | _SOURCE_FILES | tests | {"setup.cfg"}
        extra = {name for name in files - allowed if not name.startswith("fastmixture2.egg-info/")}
        if missing or extra:
            raise ValueError(
                f"Invalid source files, missing: {sorted(missing)}, unexpected: {sorted(extra)}"
            )
        version = _validateMetadata(
            archive.extractfile(f"{root}/fastmixture2/__init__.py").read().decode(),
            archive.extractfile(f"{root}/PKG-INFO").read().decode(),
        )
        if root != f"fastmixture2-{version}" or path.name != f"{root}.tar.gz":
            raise ValueError("Source filename and package versions differ")
        if check_tree:
            for name in sorted(_PKG_FILES | (_SOURCE_FILES - {"PKG-INFO"}) | tests):
                if archive.extractfile(f"{root}/{name}").read() != (_ROOT / name).read_bytes():
                    raise ValueError(f"Source archive file differs from checkout: {name}")


### Validate every distribution supplied by the build workflow
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundled", action="store_true", help="Require bundled OpenMP runtime libraries in wheels"
    )
    parser.add_argument("files", nargs="+", type=Path, help="Wheels or source archives")
    args = parser.parse_args()
    for path in args.files:
        if path.suffix == ".whl":
            _validateWheel(path, bundled=args.bundled, check_tree=True)
        elif path.name.endswith(".tar.gz"):
            _validateSource(path, check_tree=True)
        else:
            raise ValueError(f"Unsupported distribution: {path.name}")
        print(f"Validated distribution: {path.name}")


if __name__ == "__main__":
    main()
