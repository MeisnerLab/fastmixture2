"""Build the optimized fastmixture2 Cython extensions."""

__author__ = "Jonas Meisner"

import os
import platform
import sys
import tempfile
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


### Probe whether the active C compiler accepts a compile flag combination
def _compilerSupports(compiler, compile_flags, code="int main(void) { return 0; }\n"):
    with tempfile.TemporaryDirectory(prefix="fm_probe_") as tmp:
        src = Path(tmp) / "probe.c"
        src.write_text(code, encoding="utf-8")
        try:
            compiler.compile([str(src)], output_dir=tmp, extra_postargs=list(compile_flags))
        except Exception:
            return False
    return True


### Detect Clang on macOS so Apple and Homebrew Clang link the matching libomp prefix
def _isClang(compiler):
    return _compilerSupports(
        compiler,
        [],
        code="#ifndef __clang__\n#error not clang\n#endif\nint main(void) { return 0; }\n",
    )


### Detect user-specified architecture flags in environment compiler flags
def _hasArchFlag():
    flags = " ".join(os.environ.get(k, "") for k in ("CFLAGS", "CPPFLAGS", "CXXFLAGS"))
    return any(tok in flags for tok in ("-march=", "-mcpu="))


### Configure compiler-specific SIMD, OpenMP, and math flags at build time
class BuildExt(build_ext):
    def build_extensions(self):
        portable = os.environ.get("FASTMIXTURE2_PORTABLE") == "1"
        cargs = ["-O3", "-ffast-math"]
        if _compilerSupports(self.compiler, ["-O3", "-ffast-math", "-fno-finite-math-only"]):
            cargs.append("-fno-finite-math-only")
        largs = ["-lm"]
        macros = []
        if portable:
            macros.append(("FASTMIXTURE2_DISPATCH", "1"))
        elif _hasArchFlag():
            pass
        elif _compilerSupports(self.compiler, ["-march=native"]):
            cargs.append("-march=native")
        elif _compilerSupports(self.compiler, ["-mcpu=native"]):
            cargs.append("-mcpu=native")
        else:
            macros.append(("FASTMIXTURE2_DISPATCH", "1"))

        if sys.platform == "darwin" and _isClang(self.compiler):
            # Locate libomp for Clang from an explicit prefix, host env, or Homebrew
            cargs += ["-Xpreprocessor", "-fopenmp"]
            largs.append("-lomp")
            explicit = os.environ.get("LIBOMP_PREFIX")
            if explicit:
                root = Path(os.path.abspath(explicit))
                if not (root / "include" / "omp.h").is_file():
                    raise RuntimeError(f"LIBOMP_PREFIX does not contain include/omp.h: {explicit}")
                cargs.append(f"-I{root / 'include'}")
                largs += [f"-L{root / 'lib'}", f"-Wl,-rpath,{root / 'lib'}"]
            else:
                brew = (
                    ("/usr/local/opt/libomp", "/opt/homebrew/opt/libomp")
                    if platform.machine() == "x86_64"
                    else ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp")
                )
                prefixes = [
                    os.environ.get("PREFIX"),
                    sys.prefix,
                    os.environ.get("CONDA_PREFIX"),
                    *brew,
                ]
                dirs = [(Path(p) / "include", Path(p) / "lib") for p in prefixes if p]
                dirs.append((Path("/opt/local/include/libomp"), Path("/opt/local/lib/libomp")))
                for inc, lib in dirs:
                    if (inc / "omp.h").is_file():
                        cargs.append(f"-I{inc}")
                        largs += [f"-L{lib}", f"-Wl,-rpath,{lib}"]
                        break
        else:
            cargs.append("-fopenmp")
            largs.append("-fopenmp")

        for ext in self.extensions:
            link = largs.copy()
            if ext.name in ("fastmixture2.shared", "fastmixture2.sqp"):
                if sys.platform == "darwin":
                    link += ["-framework", "Accelerate"]
                elif sys.platform.startswith("linux"):
                    link += ["-ldl", "-pthread"]
            ext.define_macros = list(ext.define_macros) + macros
            ext.extra_compile_args = list(cargs)
            ext.extra_link_args = link
        super().build_extensions()


### Configure one optimized Cython extension
def extension(name):
    return Extension(name=f"fastmixture2.{name}", sources=[f"fastmixture2/{name}.pyx"])


setup(
    ext_modules=cythonize([extension(name) for name in ("em", "svd", "shared", "sqp")]),
    cmdclass={"build_ext": BuildExt},
)
