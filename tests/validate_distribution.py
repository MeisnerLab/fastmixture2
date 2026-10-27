"""Validate the package and test files in built fastmixture2 distributions."""

__author__ = "Jonas Meisner"

import ast
import configparser
import re
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

_PKG_FILES = {
    "fastmixture2/__init__.py",
    "fastmixture2/defaults.py",
    "fastmixture2/em.pyx",
    "fastmixture2/fastmixture2.py",
    "fastmixture2/functions.py",
    "fastmixture2/gpu.py",
    "fastmixture2/kernels.py",
    "fastmixture2/main.py",
    "fastmixture2/packed.pxd",
    "fastmixture2/plink.py",
    "fastmixture2/shared.pyx",
    "fastmixture2/sqp.pyx",
    "fastmixture2/svd.pyx",
    "fastmixture2/threads.pxd",
    "fastmixture2/utils.py",
}
_EXTENSIONS = {"em", "shared", "sqp", "svd"}
_EXT_RE = re.compile(r"fastmixture2/(em|shared|sqp|svd)(?:\.[A-Za-z0-9_-]+)*\.(?:pyd|so)")
_LIB_RE = re.compile(
    r"(?:fastmixture2\.libs/lib[^/]+\.so(?:\.\d+)*|fastmixture2/\.dylibs/lib[^/]+\.dylib)"
)
_SOURCE_FILES = {"LICENSE", "MANIFEST.in", "README.md", "PKG-INFO", "pyproject.toml", "setup.py"}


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
    urls = meta.get_all("Project-URL", [])
    if "Source, https://github.com/MeisnerLab/fastmixture2" not in urls:
        raise ValueError("Distribution source must point to MeisnerLab/fastmixture2")
    return versions[0]


### Check wheel contents and the public command
def _validateWheel(path):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            parts = name.rstrip("/").split("/")
            if "\\" in name or any(part in ("", ".", "..") for part in parts):
                raise ValueError(f"Invalid wheel path: {name}")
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

        roots = {name.split("/", 1)[0] for name in files - libs}
        info = {name for name in roots if name.endswith(".dist-info")}
        if len(info) != 1 or roots != {"fastmixture2"} | info:
            raise ValueError(f"Unexpected wheel roots: {sorted(roots)}")
        info = info.pop()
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


### Check that a source archive includes tests without local artifacts
def _validateSource(path):
    with tarfile.open(path, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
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


### Validate every distribution supplied by the build workflow
def main():
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        raise ValueError("Provide at least one wheel or source archive")
    for path in paths:
        if path.suffix == ".whl":
            _validateWheel(path)
        elif path.name.endswith(".tar.gz"):
            _validateSource(path)
        else:
            raise ValueError(f"Unsupported distribution: {path.name}")
        print(f"Validated distribution: {path.name}")


if __name__ == "__main__":
    main()
