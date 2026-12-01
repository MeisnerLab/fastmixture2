"""Command-line ancestry estimation workflow."""

__author__ = "Jonas Meisner"

import errno
import json
import os
import shlex
import shutil
import stat
import sys
import uuid
import zipfile
import zlib
from contextlib import ExitStack, suppress
from datetime import datetime
from itertools import product
from numbers import Integral
from time import perf_counter as time
from types import SimpleNamespace

from fastmixture2 import __version__, defaults, plink

CHECKPOINT_VERSION = 4
BATCH_MANIFEST_VERSION = 1
OUTPUT_TRANSACTION_VERSION = 1


### Enumerate genotype inputs and optional analysis metadata
def _inputPaths(args):
    paths = list(plink.files(args.bfile)) if args.bfile is not None else [args.beagle]
    paths += [pth for pth in (args.supervised, args.projection) if pth is not None]
    return paths


### Capture input identities for validation and checkpoints
def _inputFiles(args):
    from fastmixture2 import utils

    paths = _inputPaths(args)
    return list(zip(paths, utils.fileKeys(paths), strict=True))


### Bind checkpoints to the selected input and auxiliary files
def inputKey(args, files=None):
    key = [key for _, key in (_inputFiles(args) if files is None else files)]
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


### Validate checkpoint provenance with the current filesystem policy
def _checkSource(saved, source):
    from fastmixture2 import utils

    if saved == source:
        return
    message = "Checkpoint inputs do not match the analysis"
    try:
        old, new = json.loads(saved), json.loads(source)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(new):
        raise ValueError(message)
    for a, b in zip(old, new, strict=True):
        if not isinstance(a, dict) or not isinstance(b, dict):
            raise ValueError(message)
        utils.checkKey({k: a.get(k) for k in b}, b, message, b.get("path", "input"))


### Cache filesystem device/inode identities for non-bucket paths
def _pathIdentity(pth, mounts, cache):
    if pth not in cache:
        from fastmixture2.utils import _isBucketKind, _scratchKind

        key = None
        if not mounts or not _isBucketKind(_scratchKind(pth, mounts)):
            try:
                st = os.stat(pth)
                if st.st_ino != 0:
                    key = st.st_dev, st.st_ino
            except OSError:
                pass
        cache[pth] = key
    return cache[pth]


### Reject empty, directory, or aliased input and output paths
def _checkPathAliases(args, extra_inputs, writes, cache, allowed):
    from fastmixture2.utils import _mountTable

    inputs = (
        [
            (f"{ext.upper()} input", f"{pfx}.{ext}")
            for pfx in plink.prefixes(args.bfile)
            for ext in ("bed", "bim", "fam")
        ]
        if args.bfile is not None
        else [("Beagle input", args.beagle)]
    )
    inputs += [
        (name, pth)
        for name, pth in (
            ("Supervision input", args.supervised),
            ("Projection input", args.projection),
            *extra_inputs,
        )
        if pth is not None
    ]
    if cache is not None:
        writes = [
            *writes,
            ("Likelihood cache", cache),
            ("Likelihood cache metadata", f"{cache}.json"),
            ("Likelihood variant metadata", f"{cache}.meta"),
            ("Likelihood frequency cache", f"{cache}.freq.npy"),
        ]

    mounts = _mountTable()
    stats = {}
    in_paths = {}
    in_ids = {}
    for source, src in inputs:
        dst = os.path.realpath(os.path.abspath(src))
        in_paths.setdefault(dst, []).append(source)
        ident = _pathIdentity(dst, mounts, stats)
        if ident is not None:
            in_ids.setdefault(ident, []).append(source)

    out_paths = {}
    out_ids = {}
    for name, pth in writes:
        if not pth:
            raise ValueError(f"{name} path must not be empty")
        if os.path.isdir(pth):
            raise ValueError(f"{name} path is a directory: {pth}")
        dst = os.path.realpath(os.path.abspath(pth))
        ident = _pathIdentity(dst, mounts, stats)
        other = out_paths.get(dst) or (None if ident is None else out_ids.get(ident))
        if other is not None:
            raise ValueError(f"{name} path aliases {other}: {pth}")
        out_paths[dst] = name
        if ident is not None:
            out_ids[ident] = name
        matches = (*in_paths.get(dst, ()), *(() if ident is None else in_ids.get(ident, ())))
        for source in matches:
            if (name, source) in allowed:
                continue
            raise ValueError(f"{name} path aliases {source}: {pth}")


### Check input and output paths for aliases
def _validatePaths(args, q_path, p_path, se_path, log_path, cache):
    ckpt = args.checkpoint if args.checkpoint is not None else args.resume

    # Include optional outputs so stale files can be removed
    writes = [
        ("Q output", q_path),
        ("P output", p_path),
        ("Q standard-error output", se_path),
        ("Log output", log_path),
    ]
    if ckpt is not None:
        writes.append(("Checkpoint", ckpt))
    writes.append(("Output transaction", _transactionPath(q_path)))

    # Continue saving to the resumed checkpoint by default
    _checkPathAliases(
        args, (("Resume input", args.resume),), writes, cache, {("Checkpoint", "Resume input")}
    )


### Remove a temporary file if present
def _removeFile(pth):
    with suppress(FileNotFoundError):
        os.unlink(pth)


### Reserve a staging path in scratch or beside the output
def _stagePath(stack, pth, scratch=None):
    from fastmixture2.utils import _tempFile

    if scratch is not None:
        return os.path.join(scratch, os.path.basename(pth))
    fd, tmp = _tempFile(pth, ".stage")
    os.close(fd)
    stack.callback(_removeFile, tmp)
    return tmp


### Transfer finished files before publishing any output names
def _uploadOutputs(stack, pairs):
    from fastmixture2.utils import _copyTemp

    files = []
    for src, pth in pairs:
        tmp = None
        if src is not None:
            with open(src, "rb") as inp:
                tmp = _copyTemp(inp, pth, ".stage")
                stack.callback(_removeFile, tmp)
        files.append((tmp, pth))
    return files


### Canonicalize parent symlinks while keeping leaf paths intact
def _canonPath(pth):
    abs_pth = os.path.abspath(os.fspath(pth))
    parent, name = os.path.split(abs_pth)
    return os.path.join(os.path.realpath(parent), name) if name else os.path.realpath(abs_pth)


### Derive the transaction path from the Q output
def _transactionPath(q_path):
    return f"{_canonPath(q_path)}.transaction"


### Flush one directory after atomic metadata changes
def _syncDir(dr):
    from fastmixture2.utils import _fsyncFd

    try:
        fd = os.open(dr, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as err:
        if err.errno in (
            errno.EACCES,
            errno.EPERM,
            errno.EISDIR,
            errno.EINVAL,
            errno.ENOTSUP,
            errno.ENOSYS,
            errno.EOPNOTSUPP,
            errno.EROFS,
        ):
            return
        raise
    try:
        _fsyncFd(fd, readonly=True)
    finally:
        os.close(fd)


### Flush a staged output before publication
def _syncFile(pth):
    from fastmixture2.utils import _fsyncFd

    try:
        fd = os.open(pth, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as err:
        raise OSError(f"Staged output is not a readable regular file: {pth}") from err
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Staged output is not a regular file: {pth}")
        _fsyncFd(fd, readonly=True)
    finally:
        os.close(fd)


### Clone an output while keeping the visible file
def _cloneOutput(src, dst):
    from fastmixture2.utils import _fsyncFd

    try:
        os.link(src, dst, follow_symlinks=False)
        return
    except (NotImplementedError, OSError):
        pass
    made = False
    try:
        if os.path.islink(src):
            os.symlink(os.readlink(src), dst)
            made = True
        else:
            with open(src, "rb") as inp, open(dst, "xb") as out:
                made = True
                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
                out.flush()
                _fsyncFd(out.fileno())
            with suppress(OSError):
                shutil.copystat(src, dst, follow_symlinks=False)
    except BaseException:
        if made:
            _removeFile(dst)
        raise


### Atomically save compact UTF-8 JSON state
def _writeJson(pth, dat):
    from fastmixture2.utils import _fdopenTemp, _fsyncFd, _tempFile

    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    fd, tmp = _tempFile(pth)
    try:
        with _fdopenTemp(fd, tmp, "w", encoding="utf-8") as out:
            json.dump(dat, out, sort_keys=True, separators=(",", ":"))
            out.write("\n")
            out.flush()
            _fsyncFd(out.fileno())
        os.replace(tmp, pth)
        _syncDir(dr)
    except BaseException:
        _removeFile(tmp)
        raise


### Save transaction state atomically
def _writeTransaction(txn, dat):
    _writeJson(txn, dat)


### Validate transaction state and output paths
def _readTransaction(txn, allowed):
    try:
        with open(txn, encoding="utf-8") as inp:
            dat = json.load(inp)
    except (OSError, ValueError) as err:
        raise OSError(f"Invalid output transaction: {txn}") from err
    if (
        not isinstance(dat, dict)
        or type(dat.get("version")) is not int
        or dat["version"] != OUTPUT_TRANSACTION_VERSION
        or not isinstance(dat.get("state"), str)
        or dat.get("state") not in {"preparing", "publishing", "recovered", "committed"}
        or not isinstance(dat.get("files"), list)
        or not dat["files"]
    ):
        raise OSError(f"Invalid output transaction: {txn}")

    allowed = {_canonPath(pth) for pth in allowed}
    seen = set()
    for row in dat["files"]:
        if not isinstance(row, dict) or set(row) != {"target", "backup", "original"}:
            raise OSError(f"Invalid output transaction: {txn}")
        pth, old, original = row["target"], row["backup"], row["original"]
        if not isinstance(pth, str) or not isinstance(original, bool):
            raise OSError(f"Invalid output transaction: {txn}")
        pth = _canonPath(pth)
        if pth not in allowed or pth in seen:
            raise OSError(f"Unexpected target in output transaction: {pth}")
        seen.add(pth)
        if original != (old is not None):
            raise OSError(f"Invalid output transaction: {txn}")
        if old is not None:
            if not isinstance(old, str):
                raise OSError(f"Invalid output transaction: {txn}")
            old = _canonPath(old)
            name = os.path.basename(old)
            prefix = f".{os.path.basename(pth)}."
            if (
                os.path.dirname(old) != os.path.dirname(pth)
                or not name.startswith(prefix)
                or not name.endswith(".rollback")
            ):
                raise OSError(f"Invalid recovery path: {old}")
        row.update(target=pth, backup=old)
    if _canonPath(txn) != _transactionPath(dat["files"][0]["target"]):
        raise OSError(f"Invalid output transaction: {txn}")
    return dat


### Restore a backup and keep it until recovery finishes
def _restoreOutput(old, pth):
    tmp = os.path.join(os.path.dirname(pth), f".{os.path.basename(pth)}.{uuid.uuid4().hex}.restore")
    try:
        _cloneOutput(old, tmp)
        os.replace(tmp, pth)
    finally:
        _removeFile(tmp)


### Clean up recovery files and report failures
def _finishTransaction(txn, dat, strict):
    failed = []
    for row in dat["files"]:
        old = row["backup"]
        if old is not None:
            try:
                _removeFile(old)
            except OSError:
                failed.append(old)
    for dr in {os.path.dirname(row["target"]) for row in dat["files"]}:
        try:
            _syncDir(dr)
        except OSError:
            failed.append(dr)
    if not failed:
        try:
            os.unlink(txn)
            _syncDir(os.path.dirname(txn))
        except OSError:
            failed.append(txn)
    if failed:
        paths = ", ".join(failed)
        msg = (
            f"Output commit is complete, but recovery files remain: {paths}"
            if dat["state"] == "committed"
            else f"Output recovery incomplete. Recovery files: {paths}"
        )
        if strict:
            raise OSError(msg)
        print(f"Warning: {msg}", file=sys.stderr)


### Flush directory metadata for all affected transaction targets
def _syncDirs(rows):
    for dr in {os.path.dirname(row["target"]) for row in rows}:
        _syncDir(dr)


### Recover an interrupted output transaction
def _recoverOutputs(txn, allowed):
    if not os.path.lexists(txn):
        return
    dat = _readTransaction(txn, allowed)
    if dat["state"] == "publishing":
        failed = []
        for row in reversed(dat["files"]):
            pth, old = row["target"], row["backup"]
            try:
                if old is None:
                    _removeFile(pth)
                else:
                    _restoreOutput(old, pth)
            except BaseException:
                failed.append(old or pth)
        if failed:
            paths = ", ".join(reversed(failed))
            raise OSError(f"Output rollback incomplete. Recovery files: {paths}")
        _syncDirs(dat["files"])
        dat["state"] = "recovered"
        _writeTransaction(txn, dat)
    _finishTransaction(txn, dat, strict=True)


### Publish grouped outputs with interruption recovery
def _publishOutputs(pairs, recovery=None):
    pairs = [(None if tmp is None else os.fspath(tmp), _canonPath(pth)) for tmp, pth in pairs]
    txn = _transactionPath(pairs[0][1])
    allowed = [pth for _, pth in pairs] if recovery is None else recovery
    _recoverOutputs(txn, allowed)
    for tmp, _ in pairs:
        if tmp is not None:
            _syncFile(tmp)
    rows = []
    for _, pth in pairs:
        original = os.path.lexists(pth)
        old = (
            os.path.join(
                os.path.dirname(pth), f".{os.path.basename(pth)}.{uuid.uuid4().hex}.rollback"
            )
            if original
            else None
        )
        rows.append({"target": pth, "backup": old, "original": original})
    dat = {"version": OUTPUT_TRANSACTION_VERSION, "state": "preparing", "files": rows}
    _writeTransaction(txn, dat)
    try:
        # Prefer hard links for rollback copies
        for row in rows:
            if row["backup"] is not None:
                _cloneOutput(row["target"], row["backup"])
        _syncDirs(rows)
        dat["state"] = "publishing"
        _writeTransaction(txn, dat)
        for tmp, pth in pairs:
            if tmp is None:
                _removeFile(pth)
            else:
                os.replace(tmp, pth)
        _syncDirs(rows)
        dat["state"] = "committed"
        _writeTransaction(txn, dat)
    except BaseException as err:
        try:
            _recoverOutputs(txn, allowed)
        except OSError as recovery:
            raise recovery from err
        raise
    _finishTransaction(txn, dat, strict=False)


### Write one tab-indented log section
def _writeSection(out, name, rows):
    out.write(f"\n{name}:\n")
    for row in rows:
        key, sep, val = row.partition(":")

        # Capitalize prose while preserving paths
        if (
            sep
            and not row.startswith("--")
            and key not in {"Source", "P matrix", "Q matrix", "Q standard errors"}
        ):
            beg = len(val) - len(val.lstrip())
            if beg < len(val) and val[beg].isalpha():
                val = val[:beg] + val[beg].upper() + val[beg + 1 :]
            row = key + sep + val
        out.write(f"\t{row}\n")


### Atomically save the accepted optimizer state
def saveCheckpoint(pth, P, Q, L, it, mode, seed, source=""):
    import numpy as np

    from fastmixture2.utils import _bucketPath, _fdopenTemp, _fsyncFd, _tempFile

    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    fd, tmp = _tempFile(pth)
    try:
        with _fdopenTemp(fd, tmp, "wb", buffering=8 << 20) as out:
            dat = {
                "version": np.int64(CHECKPOINT_VERSION),
                "Q": np.ascontiguousarray(Q),
                "likelihood": np.float64(L),
                "iteration": np.int64(it),
                "mode": np.asarray(mode),
                "seed": np.int64(seed),
                "source": np.asarray(source),
            }

            # Reload fixed P from the validated projection input on resume
            if mode != "projection":
                dat["P"] = np.ascontiguousarray(P)

            dst = out
            if _bucketPath(pth):
                # Omit seek and tell so ZIP writes forward-only
                dst = SimpleNamespace(read=out.read, write=out.write, flush=out.flush)
            np.savez(dst, **dat)
            out.flush()
            _fsyncFd(out.fileno())
        os.replace(tmp, pth)
        _syncDir(dr)
    except BaseException:
        _removeFile(tmp)
        raise


### Load and validate one optimizer checkpoint
def loadCheckpoint(pth, M, N, K, mode, seed, source=""):
    import numpy as np

    try:
        src = np.load(pth, allow_pickle=False)
    except (EOFError, TypeError, ValueError, zipfile.BadZipFile, zlib.error) as err:
        raise ValueError("Invalid checkpoint file") from err
    try:
        with src as dat:
            req = {"version", "Q", "likelihood", "iteration", "mode", "seed", "source"}
            if not req.issubset(dat.files):
                raise ValueError("Checkpoint is missing required arrays")
            scalar = {}
            for name in req - {"Q"}:
                val = np.asarray(dat[name])
                if val.ndim != 0:
                    raise ValueError("Checkpoint scalar metadata is invalid")
                scalar[name] = val.item()
            ints = ("version", "iteration", "seed")
            if any(
                isinstance(scalar[name], (bool, np.bool_))
                or not isinstance(scalar[name], (int, np.integer))
                for name in ints
            ):
                raise ValueError("Checkpoint scalar metadata is invalid")
            if not isinstance(scalar["mode"], str) or not isinstance(scalar["source"], str):
                raise ValueError("Checkpoint scalar metadata is invalid")
            if scalar["version"] != CHECKPOINT_VERSION:
                raise ValueError("Unsupported checkpoint version")
            if scalar["mode"] != mode:
                raise ValueError("Checkpoint estimation mode does not match")
            if scalar["seed"] != seed:
                raise ValueError("Checkpoint seed does not match --seed")
            _checkSource(scalar["source"], source)
            if mode != "projection" and "P" not in dat.files:
                raise ValueError("Checkpoint is missing required arrays")
            P = np.ascontiguousarray(dat["P"], dtype=np.float64) if "P" in dat.files else None
            Q = np.ascontiguousarray(dat["Q"], dtype=np.float64)
            L = scalar["likelihood"]
            it = scalar["iteration"]
    except (
        AttributeError,
        EOFError,
        NotImplementedError,
        RuntimeError,
        TypeError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
    ) as err:
        raise ValueError("Invalid checkpoint file") from err
    if P is not None and P.shape != (M, K):
        raise ValueError("Checkpoint P dimensions do not match the analysis")
    if Q.shape != (N, K):
        raise ValueError("Checkpoint Q dimensions do not match the analysis")
    if isinstance(L, (bool, np.bool_)) or not isinstance(L, (float, int, np.floating, np.integer)):
        raise ValueError("Checkpoint optimizer metadata is invalid")
    L = float(L)
    if not np.isfinite(L) or it < 0:
        raise ValueError("Checkpoint optimizer metadata is invalid")
    from fastmixture2 import kernels

    kernels._validateFactors(P, Q, "Checkpoint")
    return P, Q, L, it


### Describe the selected analysis
def methodInfo(args, use_gpu, mode):
    gl = args.beagle is not None
    K = _fitValues(args.K)[0]
    dev = "CUDA" if use_gpu else "CPU"
    inp = "Genotype likelihoods" if gl else "Called genotypes"
    res = [f"Input: {inp}", f"Mode: {mode.capitalize()}", f"Device: {dev}"]
    if args.resume is not None:
        res.append("Initialization: checkpoint")
    elif mode == "unsupervised":
        if args.random_init:
            res.append("Initialization: random Q/P")
        elif K == 1:
            res.append("Initialization: pooled frequencies | Q = 1")
        else:
            res.append(
                f"Initialization: SVD/ALS | <= {defaults.INITIALIZATION_MARKERS} SNPs | "
                f"{defaults.SVD_POWER_ITERATIONS} power iterations"
            )
    if gl:
        res += [
            "Objective: genotype marginal likelihood",
            f"Convergence: {defaults.LIKELIHOOD_CONVERGENCE_WINDOW}-iteration window | "
            "independent float64 EM check",
        ]
    if args.restarts and K > 1:
        n = args.restarts if K >= 3 else 0
        res.append(
            f"Restarts: {args.restarts} rounds | Q permutations {args.restarts} | merge/split {n}"
        )
    return res


### Refit and score each entry-masked CV fold
def cvRun(G, P0, Q0, q_nrm0, K, rng, run):
    import numpy as np

    from fastmixture2 import functions, kernels, utils

    K = defaults.validateK(K)
    n = run["cv"]
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Entry-masked CV requires at least two folds")
    n = int(n)
    if (P0 is None) != (Q0 is None):
        raise ValueError("CV warm starts require both P and Q")
    hot = P0 is not None
    M, N = kernels.genotypeShape(G)
    gl = kernels.isLikelihood(G)
    metric = "negative log-likelihood" if gl else "error"
    if hot and (P0.shape != (M, K) or Q0.shape != (N, K)):
        raise ValueError("CV warm starts do not match the genotype dimensions")
    scores = np.empty(n)
    res = []

    # Share one disjoint entry assignment across folds
    seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    ts = time()
    start = (
        "Full-data P/Q warm start (approximate)"
        if hot
        else "Independent random Q/P (leakage-free)"
        if run.get("random_init", False)
        else "Training pooled frequencies (leakage-free)"
        if K == 1
        else "Independent masked SVD/ALS (leakage-free)"
    )
    print(f"\nCross-validation using {n} folds.")
    print(f"CV initialization: {start}.")
    functions.logInfo(run, f"CV initialization: {start}")
    cuda = run.get("gpu", False)
    gpu_cv = cuda and q_nrm0 is not None
    P = np.empty_like(P0) if hot else None
    Q = np.empty_like(Q0) if hot else None
    with ExitStack() as stack:
        out = None
        if not cuda and not gl and kernels.isMemoryMapped(G):
            with suppress(OSError):
                out = stack.enter_context(
                    utils._scratchFile(
                        plink.layout(G["data"])[2], run, prefix=".fastmixture2-cv-", buffering=0
                    )
                )
        for f in range(n):
            lap = time()
            functions.printPending(f"Fold {f + 1}/{n}")
            if gpu_cv:
                X = kernels.foldView(G, f, n, seed)
                q_nrm = q_nrm0
            else:
                try:
                    X, q_nrm = kernels.maskFold(G, f, n, seed, lazy=cuda, out=out)
                except OSError:
                    if out is None:
                        raise
                    stack.close()
                    out = None
                    X, q_nrm = kernels.maskFold(G, f, n, seed)
            if np.min(q_nrm) == 0.0:
                raise ValueError("A CV fold leaves a sample without training entries. Reduce --cv")
            if hot:
                np.copyto(P, P0)
                np.copyto(Q, Q0)
            else:
                # Initialize from training entries even when fitting on CUDA
                if run.get("random_init", False):
                    P, Q = utils.initializeRandom(X, K, rng)
                else:
                    # Prefix fold initialization details in the main log
                    def log(val):
                        functions.logInfo(run, f"CV fold {f + 1}: {val}")

                    opt = {"log": log, "scratch": run.get("scratch"), "subset_init": False}
                    for key in ("iter", "tole"):
                        if key in run:
                            opt[key] = run[key]
                    P, Q = utils.initializeUnsupervised(X, K, rng, strict=False, run=opt)
            f_run = dict(run)
            f_run.pop("log", None)
            f_run["quiet"] = True
            f_run["host_fold_nrm"] = not gpu_cv
            fit = functions.hybridRun(X, P, Q, q_nrm, None, f_run)
            res.append(
                {
                    "fold": f + 1,
                    "status": fit.get("status", "unknown"),
                    "conv": fit.get("conv", False),
                    "iter": fit.get("iter", 0),
                }
            )
            if "cv_dev" in fit:
                dev, count = fit["cv_dev"], fit["cv_count"]
            else:
                dev, count = kernels.devianceFold(G, P, Q, f, n, seed)
            if count == 0:
                raise ValueError("A CV fold contains no held-out entries")
            scores[f] = dev / count
            sec = time() - lap
            functions.printTiming(f"Fold {f + 1}/{n}", sec, replace=True)
            functions.logInfo(
                run,
                f"CV fold {f + 1}: {metric.capitalize()} {scores[f]:.5f} | {sec:.1f} s | "
                f"Iterations: {res[-1]['iter']} | Status: {res[-1]['status']}",
            )

            # Release fold arrays before the next mask
            del fit, X, q_nrm
            if not hot:
                del P, Q

    avg, std = np.mean(scores), np.std(scores)
    sec = time() - ts
    print(f"Cross-validation {metric} (SD): {avg:.5f} ({std:.5f})")
    functions.logInfo(run, f"Cross-validation elapsed: {sec:.1f} s")
    failed = [row for row in res if not row["conv"]]
    if failed:
        detail = ", ".join(f"{row['fold']} ({row['status']})" for row in failed)
        msg = f"CV folds without convergence: {detail}"
        print(msg)
        functions.logInfo(run, msg)
    return {"avg": avg, "std": std, "metric": metric, "folds": res, "conv": not failed}


### Accept scalar options from Python callers as well as command-line lists
def _fitValues(x):
    return x if isinstance(x, (list, tuple)) else (x,)


### Validate command-line arguments before setup
def _validateArgs(args):
    for K in _fitValues(args.K):
        defaults.validateK(K)
    if not isinstance(args.threads, Integral) or isinstance(args.threads, bool) or args.threads < 1:
        raise ValueError("Please select at least one thread")
    if args.threads > 0x7FFFFFFF:
        raise ValueError("Please select at most 2147483647 threads")
    if any(
        not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 1 << 63
        for seed in _fitValues(args.seed)
    ):
        raise ValueError("Please select a seed from 0 through 9223372036854775807")
    if args.iter <= 0:
        raise ValueError("Please select at least one optimizer iteration")
    if not (0.0 <= args.tole < float("inf")) or not (0.0 <= args.cv_tole < float("inf")):
        raise ValueError("Likelihood tolerances must be finite and non-negative")
    if args.supervised is not None and args.projection is not None:
        raise ValueError("Choose either supervised or projection mode")
    if args.random_init and (args.supervised is not None or args.projection is not None):
        raise ValueError("--random-init is available in unsupervised mode")
    if args.restarts < 0:
        raise ValueError("--restarts must be non-negative")
    if args.restarts and (args.supervised is not None or args.projection is not None):
        raise ValueError("--restarts is available in unsupervised mode")
    if args.allow_ambiguous and args.projection is None:
        raise ValueError("--allow-ambiguous requires --projection")
    save_gl = args.save_gl_cache
    if args.gl_cache is not None and save_gl:
        raise ValueError("Choose either --gl-cache or --save-gl-cache")
    if args.bfile is not None and (args.gl_cache is not None or save_gl):
        raise ValueError("Likelihood cache options require --beagle")
    if args.cv is not None:
        if args.cv <= 1:
            raise ValueError("Cross-validation requires at least two folds")
        if args.supervised is not None or args.projection is not None:
            raise ValueError("Cross-validation is available in unsupervised mode")
    elif args.exact_cv:
        raise ValueError("--exact-cv requires --cv")
    if args.bootstrap is not None:
        if args.bootstrap < 2:
            raise ValueError("Bootstrap uncertainty requires at least two replicates")
        if args.cv is not None:
            raise ValueError("Choose either cross-validation or bootstrap uncertainty")
        if args.beagle is not None and args.bootstrap_block is None:
            raise ValueError("Beagle bootstrap requires --bootstrap-block in SNPs")
    elif any(
        x is not None for x in (args.bootstrap_block, args.bootstrap_iter, args.bootstrap_tole)
    ):
        raise ValueError("Bootstrap controls require --bootstrap")
    if args.bootstrap_block is not None and args.bootstrap_block <= 0:
        raise ValueError("Bootstrap block length must be positive")
    if args.bootstrap_iter is not None and args.bootstrap_iter <= 0:
        raise ValueError("Bootstrap refit iterations must be positive")
    if args.bootstrap_tole is not None and not 0.0 <= args.bootstrap_tole < float("inf"):
        raise ValueError("Bootstrap likelihood tolerance must be finite and non-negative")
    for pth in (args.resume, args.supervised, args.projection):
        if pth is not None and not os.path.isfile(pth):
            raise FileNotFoundError(pth)
    if args.bfile is not None:
        for pth in plink.files(args.bfile):
            if not os.path.isfile(pth):
                raise FileNotFoundError(pth)
    elif not os.path.isfile(args.beagle):
        raise FileNotFoundError(args.beagle)


### Return the canonical analysis mode name
def _modeName(args):
    return (
        "supervised"
        if args.supervised is not None
        else "projection"
        if args.projection is not None
        else "unsupervised"
    )


### Format one batch fit key
def _batchFitKey(K, seed):
    return f"{K}:{seed}"


### Derive the active per-fit checkpoint path for a batch manifest
def _batchFitCheckpointPath(ckpt):
    return f"{_canonPath(ckpt)}.fit.npz"


### Derive the output paths for one fit
def _fitOutputPaths(args, K, seed):
    stem = f"{args.out}.K{K}.s{seed}"
    q_path, p_path = f"{stem}.Q", f"{stem}.P"
    se_path, log_path = f"{stem}.Q_se", f"{stem}.log"
    save_p = not args.no_freqs and args.projection is None
    return q_path, p_path, se_path, log_path, save_p


### List the committed output files produced by one fit
def _publishedFitPaths(args, K, seed):
    q_path, p_path, se_path, log_path, save_p = _fitOutputPaths(args, K, seed)
    out = [q_path]
    if args.bootstrap is not None:
        out.append(se_path)
    if save_p:
        out.append(p_path)
    out.append(log_path)
    return out


### Capture analysis options that must match when resuming a batch
def _batchConfig(args):
    return {
        "random_init": bool(args.random_init),
        "restarts": int(args.restarts),
        "no_freqs": bool(args.no_freqs),
        "write_info": bool(args.write_info),
        "allow_ambiguous": bool(args.allow_ambiguous),
        "cv": None if args.cv is None else int(args.cv),
        "cv_tole": float(args.cv_tole) if args.cv is not None else None,
        "exact_cv": bool(args.exact_cv),
        "bootstrap": None if args.bootstrap is None else int(args.bootstrap),
        "bootstrap_block": None if args.bootstrap_block is None else int(args.bootstrap_block),
        "bootstrap_iter": None if args.bootstrap_iter is None else int(args.bootstrap_iter),
        "bootstrap_tole": None if args.bootstrap_tole is None else float(args.bootstrap_tole),
    }


### Load and validate a batch checkpoint manifest and its completed outputs
def _loadBatchManifest(pth, mode, src_key, pairs, args):
    from fastmixture2 import utils

    msg = "Invalid batch checkpoint manifest"
    try:
        with open(pth, encoding="utf-8") as inp:
            dat = json.load(inp)
    except (OSError, UnicodeError, ValueError) as err:
        raise ValueError(msg) from err
    if (
        not isinstance(dat, dict)
        or type(dat.get("version")) is not int
        or dat["version"] != BATCH_MANIFEST_VERSION
        or not isinstance(dat.get("mode"), str)
        or not isinstance(dat.get("source"), str)
        or not isinstance(dat.get("config"), dict)
        or not isinstance(dat.get("fits"), list)
        or not isinstance(dat.get("completed"), dict)
    ):
        raise ValueError(msg)
    if dat["mode"] != mode:
        raise ValueError("Batch checkpoint estimation mode does not match")
    _checkSource(dat["source"], src_key)
    if dat["config"] != _batchConfig(args):
        raise ValueError("Batch checkpoint options do not match the analysis")
    expected_fits = [[K, seed] for K, seed in pairs]
    if dat["fits"] != expected_fits:
        raise ValueError("Batch checkpoint fits do not match --K and --seed")

    valid_keys = {_batchFitKey(K, seed): (K, seed) for K, seed in pairs}
    completed = {}
    mounts = utils._mountTable()
    for fit_key, saved_keys in dat["completed"].items():
        if fit_key not in valid_keys or not isinstance(saved_keys, list) or not saved_keys:
            raise ValueError(msg)
        K, seed = valid_keys[fit_key]
        q_path, p_path, se_path, log_path, _ = _fitOutputPaths(args, K, seed)
        _recoverOutputs(_transactionPath(q_path), (q_path, p_path, se_path, log_path))
        expected = _publishedFitPaths(args, K, seed)
        if len(saved_keys) != len(expected) or any(not isinstance(x, dict) for x in saved_keys):
            raise ValueError(msg)
        for out_pth, old in zip(expected, saved_keys, strict=True):
            if not os.path.isfile(out_pth):
                raise ValueError(f"Completed batch output is missing: {out_pth}")
            try:
                cur = utils.fileKey(out_pth, mounts)
            except OSError as err:
                raise ValueError(f"Completed batch output is missing: {out_pth}") from err
            utils.checkKey(
                {k: old.get(k) for k in cur},
                cur,
                "Completed batch output does not match manifest",
                out_pth,
            )
        completed[fit_key] = saved_keys

    active_raw = dat.get("active")
    active = None
    if active_raw is not None:
        if (
            not isinstance(active_raw, dict)
            or set(active_raw) != {"K", "seed"}
            or type(active_raw["K"]) is not int
            or type(active_raw["seed"]) is not int
        ):
            raise ValueError(msg)
        active = active_raw["K"], active_raw["seed"]
        first_pending = next((pair for pair in pairs if _batchFitKey(*pair) not in completed), None)
        if active != first_pending:
            raise ValueError(msg)
    return completed, active


### Check batch inputs, outputs, and manifest paths for aliases
def _validateBatchPaths(args, pairs, batch_ckpt, batch_resume):
    writes = []
    if batch_ckpt is not None:
        writes += [
            ("Batch checkpoint", batch_ckpt),
            ("Fit checkpoint", _batchFitCheckpointPath(batch_ckpt)),
        ]
    for K, seed in pairs:
        q_path, p_path, se_path, log_path, _ = _fitOutputPaths(args, K, seed)
        writes += [
            ("Q output", q_path),
            ("P output", p_path),
            ("Q standard-error output", se_path),
            ("Log output", log_path),
            ("Output transaction", _transactionPath(q_path)),
        ]
    cache = f"{args.out}.gl.npy" if args.save_gl_cache else args.gl_cache
    _checkPathAliases(
        args,
        (
            ("Resume manifest", batch_resume),
            (
                "Resume checkpoint",
                None if batch_resume is None else _batchFitCheckpointPath(batch_resume),
            ),
        ),
        writes,
        cache,
        {("Batch checkpoint", "Resume manifest"), ("Fit checkpoint", "Resume checkpoint")},
    )


### Run each K and seed with its own optimizer state
def main(args):
    from fastmixture2.main import setThreads

    setThreads(args.threads)
    _validateArgs(args)
    ks = tuple(dict.fromkeys(int(x) for x in _fitValues(args.K)))
    seeds = tuple(dict.fromkeys(int(x) for x in _fitValues(args.seed)))
    n = len(ks) * len(seeds)
    if len(ks) > 1 and args.projection is not None:
        raise ValueError("Projection requires a single K matching the frequency file")
    opt = vars(args).copy()
    with ExitStack() as stack:
        if n == 1:
            return _run(SimpleNamespace(**(opt | {"K": ks[0], "seed": seeds[0]})), stack)

        mode = _modeName(args)
        reuse = (
            sum(K > 1 for K in ks) > 1
            and not args.random_init
            and args.supervised is None
            and args.projection is None
        )
        pairs = tuple(product(ks, seeds))
        batch_resume = args.resume
        batch_ckpt = args.checkpoint if args.checkpoint is not None else batch_resume
        _validateBatchPaths(args, pairs, batch_ckpt, batch_resume)

        files = _inputFiles(args) if batch_ckpt is not None else None
        src_key = inputKey(args, files) if batch_ckpt is not None else None
        completed = {}
        active = None
        if batch_resume is not None:
            completed, active = _loadBatchManifest(batch_resume, mode, src_key, pairs, args)

        pending = [
            (i, K, seed)
            for i, (K, seed) in enumerate(pairs, 1)
            if _batchFitKey(K, seed) not in completed
        ]
        if not pending:
            if batch_ckpt is not None and active is None:
                _removeFile(_batchFitCheckpointPath(batch_ckpt))
            print(f"All {n} batch fits are already complete.")
            return

        manifest = None
        fit_ckpt = None
        resume_fit_ckpt = None
        batch_ckpt_path = None
        prepare_ckpt = None
        if batch_ckpt is not None:
            batch_ckpt_path = _canonPath(batch_ckpt)
            fit_ckpt = _batchFitCheckpointPath(batch_ckpt_path)
            if batch_resume is not None:
                cand = _batchFitCheckpointPath(batch_resume)
                if active is not None and os.path.isfile(cand):
                    resume_fit_ckpt = cand
            same_manifest = batch_resume is not None and os.path.realpath(
                batch_ckpt_path
            ) == os.path.realpath(os.path.abspath(batch_resume))
            manifest = {
                "version": BATCH_MANIFEST_VERSION,
                "mode": mode,
                "source": src_key,
                "config": _batchConfig(args),
                "fits": [[K, seed] for K, seed in pairs],
                "completed": completed,
                "active": (
                    {"K": active[0], "seed": active[1]}
                    if same_manifest and resume_fit_ckpt is not None
                    else None
                ),
            }
            need_write = not same_manifest or (active is not None and resume_fit_ckpt is None)
            need_remove = resume_fit_ckpt is None or fit_ckpt != resume_fit_ckpt
            if need_write or need_remove:
                # Defer modifying batch checkpoints until inputs and CUDA validation succeed
                def prepareBatchCheckpoint():
                    if need_write:
                        _writeJson(batch_ckpt_path, manifest)
                    if need_remove:
                        _removeFile(fit_ckpt)

                prepare_ckpt = prepareBatchCheckpoint

        pending_k = max(K for _, K, _ in pending)
        batch = {
            "stack": stack,
            "n": n,
            "K": max(ks),
            "K_pending": pending_k,
            "K_min": min(ks),
            "need_init": any(
                K > 1 and not (active == (K, seed) and resume_fit_ckpt is not None)
                for _, K, seed in pending
            ),
            "need_freq": any(
                not (active == (K, seed) and resume_fit_ckpt is not None) for _, K, seed in pending
            ),
        }
        if batch_ckpt is not None:
            batch["src_key"] = src_key
            batch["files"] = files
            if prepare_ckpt is not None:
                batch["prepare_ckpt"] = prepare_ckpt
        if args.gpu:
            from fastmixture2 import gpu

            batch["cuda"] = stack.enter_context(ExitStack())
            gpu._cudaScope(gpu._loadCupy(), batch["cuda"], args.threads, max_k=pending_k)

        init_groups = {}
        if reuse:
            for _, K, seed in pending:
                if K > 1 and not (active == (K, seed) and resume_fit_ckpt is not None):
                    init_groups.setdefault(seed, []).append(K)
        init_caches = {}
        init_peers = sum(len(grp) > 1 for grp in init_groups.values())
        init_budget = {"svd": 0, "panel": 0}

        try:
            for idx, (i, K, seed) in enumerate(pending, 1):
                resuming_fit = active == (K, seed) and resume_fit_ckpt is not None
                fit_opt = opt | {"K": K, "seed": seed, "checkpoint": None, "resume": None}
                batch.update(
                    i=i,
                    first=idx == 1,
                    last=idx == len(pending),
                    fit_ckpt=fit_ckpt,
                    fit_resume=resume_fit_ckpt if resuming_fit else None,
                    batch_ckpt=batch_ckpt,
                    batch_resume=batch_resume if resuming_fit else None,
                )
                if manifest is not None:
                    # Record the active fit once its first checkpoint lands on disk
                    def markActive(k_val=K, s_val=seed):
                        cur = {"K": k_val, "seed": s_val}
                        if manifest["active"] != cur:
                            manifest["active"] = cur
                            _writeJson(batch_ckpt_path, manifest)

                    batch["mark_active"] = markActive
                if reuse:
                    grp = init_groups.get(seed, ())
                    if len(grp) > 1 and K in grp:
                        cache = init_caches.get(seed)
                        if K == grp[-1]:
                            if cache is not None and ("svd" in cache or "panel" in cache):
                                cache["store"] = False
                                if "svd" not in cache:
                                    cache.pop("svd_rank", None)
                                batch["init_cache"] = cache
                                batch["init_last"] = True
                            else:
                                init_caches.pop(seed, None)
                                batch.pop("init_cache", None)
                                batch["init_last"] = False
                        else:
                            if cache is None:
                                cache = {
                                    "keep_panel": not args.restarts,
                                    "svd_rank": max(grp) - 1,
                                    "peers": init_peers,
                                    "budget": init_budget,
                                }
                                init_caches[seed] = cache
                            batch["init_cache"] = cache
                            batch["init_last"] = False
                    else:
                        batch.pop("init_cache", None)
                        batch["init_last"] = False
                with ExitStack() as fit:
                    _run(SimpleNamespace(**fit_opt), fit, batch)
                if reuse and batch.get("init_last"):
                    init_caches.pop(seed, None)
                if manifest is not None:
                    from fastmixture2 import utils

                    pub = _publishedFitPaths(args, K, seed)
                    manifest["completed"][_batchFitKey(K, seed)] = utils.fileKeys(pub)
                    manifest["active"] = None
                    _writeJson(batch_ckpt_path, manifest)
                    _removeFile(fit_ckpt)
                    if resuming_fit:
                        active = None
                        resume_fit_ckpt = None
        finally:
            if init_caches:
                from fastmixture2 import utils

                for cache in init_caches.values():
                    utils._releaseInitCache(cache)
                init_caches.clear()
            batch.pop("init_cache", None)


### Load one input snapshot and keep Beagle metadata with it
def _readData(args, stack, run, files, cache, need_v, need_freq=False):
    from fastmixture2 import utils

    if args.beagle is None:
        G, q_nrm, M, N = utils.readPlink(args.bfile, run=run)
        cached = False
        v_meta = labels = None
    else:
        v_meta = (
            stack.enter_context(
                utils._scratchFile(None, run, mode="w+b", buffering=8 * 1024 * 1024)
            )
            if need_v
            else None
        )
        labels = [] if args.write_info or args.supervised is not None else None
        G, q_nrm, M, N, cached = utils.readBeagle(
            args.beagle, cache, v_meta, run=run, samples=labels, freq=need_freq
        )
    if "cache_key" in G:
        files.append((cache, G.pop("cache_key")))
    utils.checkFiles(files, "Analysis inputs changed while reading")
    staged = G.pop("staged", ())
    files = [(pth, key) for pth, key in files if key["path"] not in staged]
    return G, q_nrm, M, N, cached, v_meta, labels, files


### Run one ancestry analysis
def _run(args, stack, batch=None):
    use_gpu = args.gpu
    gl = args.beagle is not None
    cuda = None
    if use_gpu:
        # Check CUDA before reading inputs
        from fastmixture2 import gpu

        if batch is None:
            cuda = stack.enter_context(ExitStack())
            gpu._cudaScope(gpu._loadCupy(), cuda, args.threads)
        else:
            cuda = batch["cuda"]
    from fastmixture2 import utils

    data = None if batch is None else batch.pop("data", None)
    files = batch.pop("files", None) if batch is not None and data is None else None
    if files is None:
        files = _inputFiles(args) if data is None else data[-1]
    resume_path = args.resume if batch is None else batch.get("fit_resume")
    ckpt = (
        (args.checkpoint if args.checkpoint is not None else args.resume)
        if batch is None
        else batch.get("fit_ckpt")
    )
    src_key = (
        batch["src_key"]
        if batch is not None and "src_key" in batch
        else inputKey(args, files)
        if ckpt is not None
        else None
    )
    mode = _modeName(args)
    dev = "GPU" if use_gpu else "CPU"
    check = defaults.LIKELIHOOD_PROGRESS_INTERVAL if gl else defaults.GENOTYPE_PROGRESS_INTERVAL
    q_path, p_path, se_path, log_path, save_p = _fitOutputPaths(args, args.K, args.seed)
    n_rs = args.restarts if args.K > 1 else 0
    cache = f"{args.out}.gl.npy" if args.save_gl_cache else args.gl_cache
    _validatePaths(args, q_path, p_path, se_path, log_path, cache)
    out_dir = os.path.dirname(os.path.abspath(q_path))
    os.makedirs(out_dir, exist_ok=True)
    txn = _transactionPath(q_path)

    # Recover outputs previously grouped with this Q
    _recoverOutputs(txn, (q_path, p_path, se_path, log_path))
    ts0 = time()
    scratch = stack.enter_context(utils._scratchDir()) if utils._bucketPath(out_dir) else None
    log_tmp = _stagePath(stack, log_path, scratch)
    fit = f"{batch['i']}/{batch['n']}" if batch is not None else None
    if batch is not None and not batch.get("first", batch["i"] == 1):
        print()
    print("------------------------------------------------------")
    print(f"fastmixture2 v{__version__}")
    title = f"{mode.capitalize()} mode"
    print(f"Fit {fit} | {title}" if fit else title)
    print(f"K={args.K}, seed={args.seed}, threads={args.threads}, device={dev}")
    print("------------------------------------------------------\n", flush=True)
    runtime = [] if scratch is None else [f"Output scratch: {os.path.dirname(scratch)}"]

    # Record user options and production settings
    log_opt = vars(args)
    if batch is not None:
        log_opt = log_opt | {
            "checkpoint": batch.get("batch_ckpt"),
            "resume": batch.get("batch_resume"),
        }
    with open(log_tmp, "w", encoding="utf-8") as log:
        log.write(f"fastmixture2 v{__version__}\n")
        log.write(f"Time: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
        log.write(f"Directory: {os.getcwd()}\n")
        if fit:
            log.write(f"Fit: {fit}\n")
        rows = []
        for key, val in log_opt.items():
            opt = key.replace("_", "-")
            if isinstance(val, bool):
                if val:
                    rows.append(f"--{opt}")
            elif val is not None and not (key == "cv_tole" and args.cv is None):
                if key == "bfile":
                    val = shlex.join(plink.prefixes(val))
                rows.append(f"--{opt} {val}")
        _writeSection(log, "Options", rows)
        _writeSection(
            log,
            "Method",
            methodInfo(SimpleNamespace(**(vars(args) | {"resume": resume_path})), use_gpu, mode),
        )
    import numpy as np

    from fastmixture2 import functions, kernels

    k_max = args.K if batch is None else batch["K"]
    run = {
        "seed": args.seed,
        "iter": args.iter,
        "tole": args.tole,
        "check": check,
        "gpu": use_gpu,
        "log": runtime.append,
        "scratch": out_dir,
    }

    # Load packed genotypes or likelihoods
    src = args.beagle if gl else plink.label(args.bfile)
    if data is None:
        functions.printPending("Reading data...")
    ts = time()
    rng = np.random.default_rng(args.seed)
    p_info = False
    projection = None if batch is None else batch.get("projection")
    if args.projection is not None and projection is None:
        p_src = stack.enter_context(
            open(args.projection, "r", buffering=1024 * 1024, encoding="utf-8-sig")
        )
        p_head = utils._readTextHeader(p_src)
        p_info = utils._isProjectionHeader(p_head[0])
        if args.allow_ambiguous and not p_info:
            raise ValueError("--allow-ambiguous requires an annotated --projection file")
    reused = data is not None
    if data is None:
        k_sub = args.K if batch is None else batch["K_pending"]
        run["reserve_subset"] = (
            mode == "unsupervised"
            and k_sub > 1
            and (
                args.restarts > 0
                or (
                    not args.random_init
                    and (resume_path is None if batch is None else batch.get("need_init", False))
                )
            )
        )
        need_freq = mode == "unsupervised" and (
            (args.restarts > 0 and k_sub > 1)
            or (
                not args.random_init
                and (resume_path is None if batch is None else batch.get("need_freq", False))
            )
        )
        need_v = p_info or (args.write_info and save_p)
        data = _readData(
            args,
            stack if batch is None else batch["stack"],
            run,
            files,
            cache,
            need_v,
            need_freq=need_freq,
        )
    else:
        utils.checkFiles(files, "Analysis inputs changed between fits")
    G, q_nrm, M, N, cached, v_meta, labels, files = data
    if use_gpu and (
        batch is not None or args.bootstrap is not None or n_rs > 0 or args.cv is not None
    ):
        gpu._cudaInput(G)
    if batch is not None and not batch["last"]:
        # Keep the input arrays and give each fit its own metadata
        batch["data"] = data
        G = G.copy()
    del data
    v_src = {"bfile": args.bfile, "meta": v_meta}

    # Stream physical sample identifiers for metadata validation and output
    def sampleRows():
        if labels is not None:
            return ((x, x) for x in labels)
        return utils.sampleRows(bfile=args.bfile)

    mapped = kernels.isMemoryMapped(G)
    if gl:
        storage = (
            "memory-mapped float32 likelihood cache" if mapped else "in-memory float32 likelihoods"
        )
    else:
        storage = "memory-mapped packed 2-bit" if mapped else "packed 2-bit"
    if reused or cached:
        storage += " (reused)"
    sec = time() - ts
    loaded = (
        "Reused input data." if reused else "Loaded Beagle file." if gl else "Loaded PLINK files."
    )
    functions.printTiming(loaded, sec, replace=True)
    print(f"Data size: {N} samples, {M} SNPs.")
    with open(log_tmp, "a", encoding="utf-8") as log:
        _writeSection(
            log,
            "Data",
            (f"Source: {src}", f"Matrix: {M} SNPs x {N} samples", f"Storage: {storage}"),
        )
    if np.min(q_nrm) == 0.0:
        raise ValueError("At least one sample has no observed genotypes")
    if args.cv is not None and args.cv > int(G.get("informative", np.sum(q_nrm) / 2.0)):
        raise ValueError("CV folds exceed the number of observed genotypes")
    if mode == "unsupervised" and k_max > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    if args.bootstrap is None:
        boot_h, b_chr = None, None
    else:
        boot = None if batch is None else batch.get("boot")
        if boot is None:
            boot = utils.bootBlock(args.bfile, M, args.bootstrap_block)
            if batch is not None:
                batch["boot"] = boot
        boot_h, b_chr = boot

    print("\nInitialization:")
    resumed = pops = y = None
    if resume_path is not None:
        resumed = loadCheckpoint(resume_path, M, N, args.K, mode, args.seed, src_key)
        print(f"Resumed checkpoint at iteration {resumed[3]}.")
        runtime.append(f"Checkpoint: resumed at iteration {resumed[3]}")

    # Initialize the requested analysis mode
    if args.supervised is not None:
        ts = time()
        labels_ref = None if batch is None else batch.get("supervision")
        if labels_ref is None:
            y, info = utils.readSupervision(args.supervised, N, sampleRows())
        else:
            y, info = labels_ref
        k_min = args.K if batch is None else batch["K_min"]
        if np.min(y) < 0 or np.max(y) > k_min:
            raise ValueError("Supervision labels must be integers from 0 through K")
        y = y.astype(np.uint8, copy=False)
        if batch is not None and labels_ref is None:
            batch["supervision"] = y, info
        fixed = np.count_nonzero(y)
        if fixed == 0:
            raise ValueError("Supervised estimation requires at least one reference sample")

        if resumed is None:
            P = rng.random(size=(M, args.K))
            Q = rng.random(size=(N, args.K))
            ref = None if batch is None else batch.get("reference")
            if ref is None:
                cols = np.unique(y[y > 0]) - 1
                P[:, cols] = 0.5
                kernels.initP(G, P, y)
                if batch is not None and M * len(cols) * P.itemsize <= defaults.BATCH_CACHE_BYTES:
                    batch["reference"] = cols, P[:, cols]
            else:
                cols, F = ref
                np.clip(P, 1e-5, 1.0 - 1e-5, out=P)
                P[:, cols] = F
            kernels.initQ(Q, y)
        else:
            P, Q = resumed[:2]
            kernels.superQ(Q, y)
        sec = time() - ts
        functions.printTiming("Supervised initialization.", sec)
        meta = "FID/IID validated" if info else "sample order assumed"
        print(f"Sample metadata: {meta}.")
        runtime.append(
            f"Supervised initialization: {sec:.1f} s | {fixed}/{N} fixed samples | {meta}"
        )
    elif args.projection is not None:
        ts = time()
        if projection is None:
            ref_src = v_src if p_info and v_src.get("bfile") is not None else None
            rows = None if not p_info or ref_src is not None else utils.variantRows(**v_src)
            projection = utils._readProjection(
                p_src, p_head, M, args.K, rows, args.allow_ambiguous, ref_src=ref_src
            )
            p_src.close()
            np.clip(projection[0], 1e-5, 1.0 - 1e-5, out=projection[0])
            if batch is not None:
                batch["projection"] = projection
        P, flips, n_amb, pops = projection

        if resumed is None:
            Q = rng.random(size=(N, args.K))
            np.clip(Q, 1e-5, 1.0 - 1e-5, out=Q)
            Q /= np.sum(Q, axis=1, keepdims=True)
        else:
            P0, Q = resumed[:2]
            if P0 is not None and not np.allclose(P0, P, atol=1e-12, rtol=0.0):
                raise ValueError("Checkpoint frequencies do not match --projection")
            del P0
        sec = time() - ts
        functions.printTiming("Projection initialization.", sec)
        if flips is None:
            meta = "variant order assumed"
        else:
            meta = f"variants validated ({flips} flipped"
            if n_amb:
                meta += f", {n_amb} strand-ambiguous trusted"
            meta += ")"
        print(f"Variant metadata: {meta}.")
        runtime.append(
            f"Projection initialization: {sec:.1f} s | P matrix {args.projection} | {meta}"
        )
    else:
        # Initialize the unsupervised factors
        if resumed is None:
            label = (
                "Random initialization"
                if args.random_init
                else "Pooled-frequency initialization"
                if args.K == 1
                else "SVD/ALS initialization"
            )
            functions.printPending(f"{label}.")
            ts = time()
            if batch is not None and "init_cache" in batch:
                run["init_cache"] = batch["init_cache"]
            if batch is not None and gl and not args.random_init and "freq" not in G:
                if "freq" in batch:
                    G["freq"] = batch["freq"]
            if args.random_init:
                P, Q = utils.initializeRandom(G, args.K, rng)
            elif use_gpu:
                P, Q = gpu.initializeUnsupervised(G, args.K, rng, run=run)
            else:
                P, Q = utils.initializeUnsupervised(G, args.K, rng, run=run)
            run.pop("init_cache", None)
            if batch is not None and batch.get("init_last"):
                utils._releaseInitCache(batch.pop("init_cache", None))
            if batch is not None and gl:
                if "freq" in G and not batch["last"]:
                    batch["freq"] = G["freq"]
                elif batch["last"] and not n_rs:
                    batch.pop("freq", None)
            sec = time() - ts
            if "init" in run:
                label = "SVD/ALS and subset refinement"
            functions.printTiming(f"{label}.", sec, replace=True)
            runtime.append(f"{label}: {sec:.1f} s")
        else:
            P, Q = resumed[:2]

    # Restarts reuse pooled frequencies for full-marker projection
    if not n_rs:
        G.pop("freq", None)

    # Reject input changes during parsing or initialization
    utils.checkFiles(files, "Analysis inputs changed while reading")
    if batch is not None and (prep := batch.pop("prepare_ckpt", None)) is not None:
        prep()

    if resumed is not None:
        if not use_gpu:
            like = functions._loglike(G, q_nrm)
            L_resume = like(G, P, Q)
            if not np.isfinite(L_resume):
                raise ValueError("Checkpoint estimates have a non-finite data likelihood")

            # Recompute the CPU likelihood before resuming
            run["L0"] = L_resume

        # CUDA scores resumed estimates after their single host-to-device transfer
        run["off"] = resumed[3]
        run["resumed"] = True
    del resumed
    if ckpt is not None:
        mark_active = None if batch is None else batch.get("mark_active")

        # Persist the latest accepted optimizer state
        def saveAccepted(P1, Q1, L, it):
            utils.checkFiles(files, "Analysis inputs changed during optimization")
            saveCheckpoint(ckpt, P1, Q1, L, it, mode, args.seed, src_key)
            if mark_active is not None:
                mark_active()

        run["save"] = saveAccepted

    # Run fixed-P projection or joint P/Q estimation
    res = functions.hybridRun(G, P, Q, q_nrm, y, run, fixed=args.projection is not None)
    rs_log = []
    if n_rs:
        if batch is not None and gl and "freq" not in G and "freq" in batch:
            G["freq"] = batch["freq"]
        rs_rng = np.random.default_rng([args.seed, 0x5253])
        opt = {**run, "log": rs_log.append, "scratch_log": runtime.append}
        res = functions.restartRun(G, P, Q, q_nrm, rs_rng, opt, res, n_rs)
        if batch is not None and gl:
            if "freq" in G and not batch["last"]:
                batch["freq"] = G["freq"]
            elif batch["last"]:
                batch.pop("freq", None)
        G.pop("freq", None)

    # Refit isolated entry-masked folds from scalable or exact starts
    if args.cv is not None:
        cv_run = dict(run)
        for key in ("save", "L0", "off", "resumed"):
            cv_run.pop(key, None)
        cv_run["tole"] = args.cv_tole
        cv_run["cv"] = args.cv
        cv_run["random_init"] = args.random_init
        cv_rng = np.random.default_rng([args.seed, 0x4356])
        P0, Q0 = (None, None) if args.exact_cv else (P, Q)
        cv_res = cvRun(G, P0, Q0, q_nrm, args.K, cv_rng, cv_run)

    # Refit moving-block replicates from the full-data estimate
    Q_se = None
    if args.bootstrap is not None:
        boot_run = {
            "gpu": use_gpu,
            "boot": args.bootstrap,
            "block": boot_h,
            "chrom": b_chr,
            "fixed": args.projection is not None,
            "boot_iter": args.bootstrap_iter or defaults.BOOT_ITERATIONS,
            "boot_tole": args.bootstrap_tole,
            "log": runtime.append,
        }
        boot_rng = np.random.default_rng([args.seed, 0x4253])
        Q_se = functions.bootRun(G, P, Q, y, boot_rng, boot_run)

    # Release unshared input and CUDA storage before writing results
    utils.checkFiles(files, "Analysis inputs changed during optimization")
    if batch is not None and "informative" in G and "data" in batch:
        batch["data"][0]["informative"] = G["informative"]
    del G
    if cuda is not None and (batch is None or batch["last"]):
        cuda.close()

    # Save estimates in physical input order
    q_tmp = _stagePath(stack, q_path, scratch)
    q_raw = ("fam", args.bfile) if args.write_info and labels is None else None
    q_rows = sampleRows() if args.write_info and q_raw is None else None
    utils.saveQ(q_tmp, Q, rows=q_rows, pops=pops, raw_src=q_raw, atomic=False)
    se_tmp = None
    if Q_se is not None:
        se_tmp = _stagePath(stack, se_path, scratch)
        se_rows = sampleRows() if args.write_info and q_raw is None else None
        utils.saveQ(se_tmp, Q_se, rows=se_rows, pops=pops, raw_src=q_raw, atomic=False)
    p_tmp = None
    if save_p:
        p_tmp = _stagePath(stack, p_path, scratch)
        p_raw = (
            ("bim", v_src["bfile"])
            if args.write_info and v_src["bfile"] is not None
            else ("meta", v_src["meta"])
            if args.write_info and v_src["meta"] is not None
            else None
        )
        utils.saveP(p_tmp, P, raw_src=p_raw, atomic=False)

    t_tot = time() - ts0
    t_min = int(t_tot // 60)
    t_sec = int(t_tot - t_min * 60)

    # Append final convergence and output details
    with open(log_tmp, "a", encoding="utf-8") as log:
        _writeSection(log, "Runtime", runtime)
        if rs_log:
            _writeSection(log, "Restart results", rs_log)
        rows = [f"Final log-likelihood: {res['like']:.17g}"]
        if args.cv is not None:
            cv_name = cv_res.get("metric", "error")
            rows += [
                f"Cross-validation {cv_name}: {cv_res['avg']:.5f}",
                f"Cross-validation SD: {cv_res['std']:.5f}",
            ]
        if Q_se is not None:
            rows.append(f"Mean Q standard error: {Q_se.mean():.6f}")
        rows += [
            f"Status: {res['status']}",
            f"Iterations: {res['iter']}",
            f"Elapsed: {t_min}m{t_sec}s",
        ]
        _writeSection(log, "Results", rows)
        rows = [
            f"Q matrix: {q_path}",
            f"Q values: {N} samples x {args.K} components = {N * args.K}",
        ]
        if Q_se is not None:
            rows += [
                f"Q standard errors: {se_path}",
                f"Q standard-error values: {N} samples x {args.K} components = {Q_se.size}",
            ]
        if save_p:
            rows += [
                f"P matrix: {p_path}",
                f"P values: {M} variants x {args.K} components = {M * args.K}",
            ]
        rows.append("Numeric format: 10 decimal places")
        if args.write_info:
            info = "FID/IID in Q"
            if Q_se is not None:
                info += " and Q_se"
            if save_p:
                info += " and SNP/A1/A2 in P"
            rows.append(f"Identifiers: {info}")
        _writeSection(log, "Output", rows)

    # Recheck inputs after writing any output identifiers
    utils.checkFiles(files, "Analysis inputs changed during optimization")
    pairs = [(q_tmp, q_path), (se_tmp, se_path), (p_tmp, p_path), (log_tmp, log_path)]
    if scratch is not None:
        pairs = _uploadOutputs(stack, pairs)
    _publishOutputs(pairs, (q_path, p_path, se_path, log_path))
    print(f"\nTotal elapsed time: {t_min}m{t_sec}s")
    print(f"Saved Q matrix as {q_path}")
    if Q_se is not None:
        print(f"Saved Q standard errors as {se_path}")
    if save_p:
        print(f"Saved P matrix as {p_path}")
    print(f"Saved log file as {log_path}")
