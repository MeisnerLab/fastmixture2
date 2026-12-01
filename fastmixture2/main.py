"""Command-line entry point."""

__author__ = "Jonas Meisner"

import argparse
import os
import sys
from numbers import Integral

from fastmixture2 import __version__, defaults

# Preserve inherited OpenMP thread limits
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "FLEXIBLAS_NUM_THREADS",
    "AOCL_NUM_THREADS",
    "NVPL_BLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
)


### Set thread limits before imports and update already loaded runtimes
def setThreads(n):
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("Please select at least one thread")
    if n > 0x7FFFFFFF:
        raise ValueError("Please select at most 2147483647 threads")
    n = int(n)
    val = str(n)
    for key in THREAD_ENV:
        os.environ[key] = val
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["OMP_MAX_ACTIVE_LEVELS"] = "1"
    os.environ.pop("OMP_NESTED", None)
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ.pop("MKL_DOMAIN_NUM_THREADS", None)
    loaded = (
        "numpy",
        "scipy",
        "fastmixture2.em",
        "fastmixture2.svd",
        "fastmixture2.shared",
        "fastmixture2.sqp",
    )
    if any(key in sys.modules for key in loaded):
        from threadpoolctl import ThreadpoolController, threadpool_limits

        from fastmixture2 import shared

        threadpool_limits(limits=n)
        shared.setThreads(n)

        # Apply non-dynamic single-level limits to every distinct OpenMP runtime
        for lib in ThreadpoolController().lib_controllers:
            if lib.user_api == "openmp":
                for name, arg in (("omp_set_dynamic", 0), ("omp_set_max_active_levels", 1)):
                    fn = getattr(lib.dynlib, name, None)
                    if fn is not None:
                        try:
                            fn(arg)
                        except OSError:
                            pass


### Build the fastmixture2 command-line parser
def buildParser():
    parser = argparse.ArgumentParser(prog="fastmixture2", allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"fastmixture2 v{__version__}")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "-b",
        "--bfile",
        metavar="PLINK",
        nargs="+",
        help="Ordered PLINK prefixes (.bed, .bim, .fam)",
    )
    inputs.add_argument(
        "--beagle", metavar="FILE", help="Genotype likelihoods in gzipped ANGSD Beagle format"
    )
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--gl-cache", metavar="FILE", help="Read or write an explicit likelihood cache"
    )
    cache.add_argument(
        "--save-gl-cache", action="store_true", help="Save and reuse OUTPUT.gl.npy for Beagle input"
    )
    parser.add_argument(
        "-k",
        "--K",
        metavar="INT",
        type=int,
        nargs="+",
        required=True,
        help=f"One or more numbers of ancestral components (1..{defaults.K_MAX})",
    )
    parser.add_argument(
        "-t", "--threads", metavar="INT", type=int, default=1, help="Number of threads (1)"
    )
    parser.add_argument(
        "-s", "--seed", metavar="INT", type=int, nargs="+", default=42, help="Random seeds (42)"
    )
    parser.add_argument(
        "--random-init", action="store_true", help="Initialize unsupervised Q/P randomly"
    )
    parser.add_argument(
        "--restarts",
        metavar="INT",
        type=int,
        default=0,
        help="Restart rounds per unsupervised fit (0)",
    )
    parser.add_argument(
        "-o",
        "--out",
        metavar="OUTPUT",
        default="fastmixture2",
        help="Prefix output name (fastmixture2)",
    )
    parser.add_argument(
        "--iter",
        metavar="INT",
        type=int,
        default=1000,
        help="Maximum optimizer iterations per stage (1000)",
    )
    parser.add_argument(
        "--tole",
        metavar="FLOAT",
        type=float,
        default=defaults.OPTIMIZER_TOLERANCE,
        help=f"Mean log-likelihood gain per informative entry ({defaults.OPTIMIZER_TOLERANCE:g})",
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Use NVIDIA CUDA for ancestry estimation"
    )
    parser.add_argument("--supervised", metavar="FILE", help="Path to population assignment file")
    parser.add_argument(
        "--projection", metavar="FILE", help="Path to ancestral allele frequencies file"
    )
    parser.add_argument(
        "--allow-ambiguous",
        action="store_true",
        help="Trust listed allele order for A/T and C/G projection variants",
    )
    parser.add_argument(
        "--cv",
        metavar="INT",
        type=int,
        help="Number of entry-masked CV folds using scalable full-data warm starts",
    )
    parser.add_argument(
        "--cv-tole",
        metavar="FLOAT",
        type=float,
        default=1e-7,
        help="Optimizer tolerance within each CV fold (1e-7)",
    )
    parser.add_argument(
        "--exact-cv",
        action="store_true",
        help="Use leakage-free independent training starts for every CV fold",
    )
    parser.add_argument(
        "--bootstrap",
        nargs="?",
        const=defaults.BOOT_REPLICATES,
        type=int,
        metavar="INT",
        help=(
            f"Estimate Q standard errors with moving-block replicates ({defaults.BOOT_REPLICATES})"
        ),
    )
    parser.add_argument(
        "--bootstrap-block",
        type=int,
        metavar="INT",
        help=(
            "Bootstrap block length in SNPs "
            f"(default: average {defaults.BOOT_BLOCK_CM:g} cM from usable BIM map spans)"
        ),
    )
    parser.add_argument(
        "--bootstrap-iter",
        type=int,
        metavar="INT",
        help=f"Maximum SQP/ZAL iterations per bootstrap refit ({defaults.BOOT_ITERATIONS})",
    )
    parser.add_argument(
        "--bootstrap-tole",
        type=float,
        metavar="FLOAT",
        help="Stop bootstrap refits at this mean informative-entry likelihood gain",
    )
    parser.add_argument(
        "--checkpoint", metavar="FILE", help="Atomically save resumable accepted estimates"
    )
    parser.add_argument("--resume", metavar="FILE", help="Resume from a fastmixture2 checkpoint")
    parser.add_argument("--no-freqs", action="store_true", help="Do not save P-matrix")
    parser.add_argument(
        "--write-info", action="store_true", help="Add identifiers to Q, P and Q_se"
    )
    return parser


### Parse command-line options and run fastmixture2
def main(argv=None):
    parser = buildParser()

    args = sys.argv[1:] if argv is None else argv
    if not args:
        parser.print_help()
        return
    cfg = parser.parse_args(args)
    try:
        setThreads(cfg.threads)
    except ValueError as err:
        parser.error(str(err))

    # Import numerical libraries after setting thread limits
    from fastmixture2 import fastmixture2

    try:
        fastmixture2.main(cfg)
    except (MemoryError, OSError, ValueError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
