"""Run the installed package tests with explicit native thread limits."""

__author__ = "Jonas Meisner"

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path

import fastmixture2
from fastmixture2.main import setThreads


### Configure the runtime before discovering numerical tests
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1, help="Number of native threads (1)")
    parser.add_argument(
        "--require-cuda", action="store_true", help="Require CUDA without skipped tests"
    )
    args = parser.parse_args()
    setThreads(args.threads)

    tests = Path(__file__).resolve().parent
    package = Path(fastmixture2.__file__).resolve()
    if package.is_relative_to(tests.parent / "fastmixture2"):
        raise RuntimeError("Install the built wheel before running the installed-package suite")
    if args.require_cuda:
        from fastmixture2 import gpu

        gpu._loadCupy()

    print(f"Installed package: {package}", flush=True)
    print(f"Native threads: {args.threads}", flush=True)

    # CLI tests can change the loaded runtimes for subsequent tests
    class Result(unittest.TextTestResult):
        def startTest(self, test):
            setThreads(args.threads)
            super().startTest(test)

    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            suite = unittest.defaultTestLoader.discover(str(tests))
            result = unittest.TextTestRunner(verbosity=2, buffer=True, resultclass=Result).run(
                suite
            )
        finally:
            os.chdir(cwd)
    if args.require_cuda and result.skipped:
        print("Required CUDA validation has skipped tests", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(not result.wasSuccessful())


if __name__ == "__main__":
    main()
