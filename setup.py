"""Build the optimized fastmixture2 Cython extensions."""

__author__ = "Jonas Meisner"

import os
import sys
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

COMPILE_ARGS = ["-O3", "-ffast-math"]
BASE_LINK_ARGS = ["-lm"]
MACROS = []

# Portable builds select explicit SIMD at import
if os.environ.get("FASTMIXTURE2_PORTABLE") == "1":
    MACROS.append(("FASTMIXTURE2_DISPATCH", "1"))
else:
    COMPILE_ARGS.append("-march=native")
if sys.platform == "darwin":
    # Locate libomp from an explicit prefix, Conda, or Homebrew
    COMPILE_ARGS += ["-Xpreprocessor", "-fopenmp"]
    BASE_LINK_ARGS.append("-lomp")
    prefixes = [
        os.environ.get("LIBOMP_PREFIX"),
        os.environ.get("CONDA_PREFIX"),
        "/opt/homebrew/opt/libomp",
        "/usr/local/opt/libomp",
    ]
    for prefix in prefixes:
        if prefix and (Path(prefix) / "include" / "omp.h").is_file():
            COMPILE_ARGS.append(f"-I{prefix}/include")
            BASE_LINK_ARGS.append(f"-L{prefix}/lib")
            break
else:
    COMPILE_ARGS.append("-fopenmp")
    BASE_LINK_ARGS.append("-fopenmp")


### Configure one optimized Cython extension
def extension(name):
    link = BASE_LINK_ARGS.copy()
    if name in ("shared", "sqp") and sys.platform == "darwin":
        link += ["-framework", "Accelerate"]
    return Extension(
        name=f"fastmixture2.{name}",
        sources=[f"fastmixture2/{name}.pyx"],
        define_macros=MACROS,
        extra_compile_args=COMPILE_ARGS,
        extra_link_args=link,
    )


setup(ext_modules=cythonize([extension(name) for name in ("em", "svd", "shared", "sqp")]))
