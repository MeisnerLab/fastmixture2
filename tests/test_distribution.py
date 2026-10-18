"""Check wheels with repaired OpenMP runtime libraries."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
import zipfile
from pathlib import Path

from validate_distribution import _EXTENSIONS, _PKG_FILES, _validateWheel


### Keep repaired libraries separate from package contents
class DistributionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fastmixture2-1.2.3-cp314-cp314-linux_x86_64.whl"
        info = "fastmixture2-1.2.3.dist-info"
        self.files = dict.fromkeys(_PKG_FILES, "")
        self.files.update({f"fastmixture2/{name}.so": "" for name in _EXTENSIONS})
        self.files["fastmixture2/__init__.py"] = '__version__ = "1.2.3"\n'
        self.files[f"{info}/METADATA"] = (
            "Metadata-Version: 2.4\nName: fastmixture2\nVersion: 1.2.3\n"
            "Project-URL: Source, https://github.com/MeisnerLab/fastmixture2\n"
        )
        self.files[f"{info}/entry_points.txt"] = (
            "[console_scripts]\nfastmixture2 = fastmixture2.main:main\n"
        )

    def checkWheel(self, extra=()):
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, data in self.files.items():
                archive.writestr(name, data)
            for name in extra:
                archive.writestr(name, "")
        _validateWheel(self.path)

    def test_unrepaired_wheel_remains_valid(self):
        self.checkWheel()

    def test_linux_repaired_runtime_libraries_are_allowed(self):
        self.checkWheel(
            (
                "fastmixture2.libs/libgomp-7d204283.so.1.0.0",
                "fastmixture2.libs/libquadmath-8c3e1296.so.0",
                "fastmixture2.libs/libgcc_s-134fc219.so",
            )
        )

    def test_macos_repaired_runtime_libraries_are_allowed(self):
        self.path = self.path.with_name("fastmixture2-1.2.3-cp314-cp314-macosx_14_0_arm64.whl")
        self.checkWheel(("fastmixture2/.dylibs/libomp.dylib",))

    def test_unrelated_files_remain_rejected(self):
        for name in (
            "fastmixture2/experimental.py",
            "fastmixture2/.dylibs/helper.py",
            "fastmixture2/.dylibs/nested/libomp.dylib",
            "fastmixture2.libs/helper.py",
            "fastmixture2.libs/nested/libgomp.so.1",
            "another.libs/libgomp.so.1",
            "benchmarks/result.txt",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.checkWheel((name,))

    def test_noncanonical_paths_are_rejected(self):
        for name in (
            "/fastmixture2.libs/libgomp.so.1",
            "fastmixture2.libs/../libgomp.so.1",
            "fastmixture2/.dylibs/../libomp.dylib",
            "fastmixture2-1.2.3.dist-info/../../outside",
            "fastmixture2-1.2.3.dist-info/./METADATA.copy",
            "fastmixture2-1.2.3.dist-info//extra",
            "fastmixture2-1.2.3.dist-info\\..\\outside",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Invalid wheel path"):
                self.checkWheel((name,))

    def test_repaired_libraries_do_not_replace_required_extensions(self):
        del self.files["fastmixture2/em.so"]
        with self.assertRaisesRegex(ValueError, "Invalid wheel package files"):
            self.checkWheel(("fastmixture2.libs/libgomp-7d204283.so.1.0.0",))
