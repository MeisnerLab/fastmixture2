"""Build the optimized fastmixture2 Cython extensions."""

__author__ = "Jonas Meisner"

import os
import sys
import tempfile
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


### Probe whether the active C compiler accepts a compile/link flag combination
def _compilerSupports(
    compiler, compile_flags, link_flags=(), code="int main(void) { return 0; }\n"
):
    with tempfile.TemporaryDirectory(prefix="fm_probe_") as tmp:
        src = Path(tmp) / "probe.c"
        src.write_text(code, encoding="utf-8")
        try:
            objs = compiler.compile([str(src)], output_dir=tmp, extra_postargs=list(compile_flags))
            if link_flags:
                compiler.link_executable(
                    objs, str(Path(tmp) / "probe"), extra_postargs=list(link_flags)
                )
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
        if self.compiler.compiler_type == "msvc":
            cargs = ["/O2", "/fp:fast"]
            if _compilerSupports(self.compiler, ["/std:c11"]):
                cargs.append("/std:c11")
            cargs.append(
                "/openmp:llvm" if _compilerSupports(self.compiler, ["/openmp:llvm"]) else "/openmp"
            )
            for ext in self.extensions:
                ext.extra_compile_args = list(cargs)
                ext.extra_link_args = []
                if portable:
                    ext.define_macros = list(ext.define_macros) + [("FASTMIXTURE2_DISPATCH", "1")]
            super().build_extensions()
            return

        cargs = ["-O3", "-ffast-math"]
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
            prefixes = [
                os.environ.get("LIBOMP_PREFIX"),
                os.environ.get("PREFIX"),
                sys.prefix,
                os.environ.get("CONDA_PREFIX"),
                "/opt/homebrew/opt/libomp",
                "/usr/local/opt/libomp",
                "/opt/local/lib/libomp",
            ]
            for prefix in prefixes:
                if prefix and (Path(prefix) / "include" / "omp.h").is_file():
                    cargs.append(f"-I{prefix}/include")
                    largs += [f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib"]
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
                    link.append("-ldl")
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
