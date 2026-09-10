"""Command-line ancestry estimation workflow."""

__author__ = "Jonas Meisner"

import errno
import json
import os
import shutil
import stat
import sys
import tempfile
import uuid
import zipfile
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from time import perf_counter as time

from fastmixture2 import __version__, defaults

CHECKPOINT_VERSION = 4
OUTPUT_TRANSACTION_VERSION = 1


### Bind checkpoints to the selected input and auxiliary files
def inputKey(args):
    paths = (
        [f"{args.bfile}.{ext}" for ext in ("bed", "bim", "fam")]
        if args.bfile is not None
        else [args.beagle]
    )
    paths += [pth for pth in (args.supervised, args.projection) if pth is not None]
    key = []
    # Bind by metadata without hashing a potentially biobank-scale payload
    for pth in paths:
        st = os.stat(pth)
        key.append(
            {
                "path": os.path.realpath(pth),
                "device": st.st_dev,
                "inode": st.st_ino,
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ctime_ns": st.st_ctime_ns,
            }
        )
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


### Test paths by resolved name and existing filesystem identity
def _samePath(a, b):
    a = os.path.realpath(os.path.abspath(a))
    b = os.path.realpath(os.path.abspath(b))
    if a == b:
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


### Protect every immutable input from writable analysis artifacts
def _validatePaths(args, q_path, p_path, se_path, log_path, cache):
    inputs = (
        [
            ("BED input", f"{args.bfile}.bed"),
            ("BIM input", f"{args.bfile}.bim"),
            ("FAM input", f"{args.bfile}.fam"),
        ]
        if args.bfile is not None
        else [("Beagle input", args.beagle)]
    )
    inputs += [
        (name, pth)
        for name, pth in (
            ("Supervision input", args.supervised),
            ("Projection input", args.projection),
            ("Resume input", args.resume),
        )
        if pth is not None
    ]
    ckpt = args.checkpoint or args.resume
    # Optional outputs are also writable tombstones for stale generations
    writes = [
        ("Q output", q_path),
        ("P output", p_path),
        ("Q standard-error output", se_path),
        ("Log output", log_path),
    ]
    if cache is not None:
        writes += [
            ("Likelihood cache", cache),
            ("Likelihood cache metadata", f"{cache}.json"),
            ("Likelihood frequency cache", f"{cache}.freq.npy"),
            ("Likelihood cache lock", f"{cache}.lock"),
        ]
    if ckpt is not None:
        writes.append(("Checkpoint", ckpt))
    transaction = _transactionPath(q_path)
    writes += [
        ("Output transaction", transaction),
        ("Output transaction lock", _transactionLock(transaction)),
    ]

    for i, (name, pth) in enumerate(writes):
        if os.path.isdir(pth):
            raise ValueError(f"{name} path is a directory: {pth}")
        for other, other_pth in writes[:i]:
            if _samePath(pth, other_pth):
                raise ValueError(f"{name} path aliases {other}: {pth}")
        for source, source_pth in inputs:
            same = _samePath(pth, source_pth)
            # A resumed checkpoint remains the active atomic checkpoint by default
            if name == "Checkpoint" and source == "Resume input" and same:
                continue
            if same:
                raise ValueError(f"{name} path aliases {source}: {pth}")


### Remove one temporary file when it still exists
def _removeFile(pth):
    with suppress(FileNotFoundError):
        os.unlink(pth)


### Reserve one same-filesystem staging path for grouped output
def _stagePath(stack, pth):
    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    os.makedirs(dr, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(pth)}.", suffix=".stage", dir=dr)
    os.close(fd)
    stack.callback(_removeFile, tmp)
    return tmp


### Name the durable transaction from its mandatory Q output
def _transactionPath(q_path):
    return f"{os.path.abspath(q_path)}.transaction"


### Name one hidden persistent transaction lock
def _transactionLock(transaction):
    dr, name = os.path.split(transaction)
    return os.path.join(dr, f".{name}.lock")


### Serialize publishers sharing one output prefix
@contextmanager
def _outputLock(transaction):
    import fcntl

    fd = os.open(_transactionLock(transaction), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


### Flush one directory after atomic metadata changes
def _syncDir(dr):
    fd = os.open(dr, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as err:
        # Some network and non-POSIX filesystems do not fsync directories
        if err.errno not in {errno.EINVAL, errno.ENOTSUP}:
            raise
    finally:
        os.close(fd)


### Flush one regular staged output before publication
def _syncFile(pth):
    try:
        fd = os.open(pth, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as err:
        raise OSError(f"Staged output is not a readable regular file: {pth}") from err
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Staged output is not a regular file: {pth}")
        os.fsync(fd)
    finally:
        os.close(fd)


### Clone one output without removing the visible generation
def _cloneOutput(src, dst):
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
                os.fsync(out.fileno())
            shutil.copystat(src, dst, follow_symlinks=False)
    except BaseException:
        if made:
            _removeFile(dst)
        raise


### Atomically persist one transaction state
def _writeTransaction(transaction, dat):
    dr = os.path.dirname(transaction)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(transaction)}.", suffix=".tmp", dir=dr)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(dat, out, sort_keys=True, separators=(",", ":"))
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, transaction)
        _syncDir(dr)
    except BaseException:
        _removeFile(tmp)
        raise


### Validate a transaction before touching any named output
def _readTransaction(transaction, allowed):
    try:
        with open(transaction) as inp:
            dat = json.load(inp)
    except (OSError, ValueError) as err:
        raise OSError(f"Invalid output transaction: {transaction}") from err
    if (
        not isinstance(dat, dict)
        or type(dat.get("version")) is not int
        or dat["version"] != OUTPUT_TRANSACTION_VERSION
        or dat.get("state") not in {"preparing", "publishing", "recovered", "committed"}
        or not isinstance(dat.get("files"), list)
        or not dat["files"]
    ):
        raise OSError(f"Invalid output transaction: {transaction}")

    allowed = {os.path.abspath(os.fspath(pth)) for pth in allowed}
    seen = set()
    for row in dat["files"]:
        if not isinstance(row, dict) or set(row) != {"target", "backup", "original"}:
            raise OSError(f"Invalid output transaction: {transaction}")
        pth, old, original = row["target"], row["backup"], row["original"]
        if not isinstance(pth, str) or not isinstance(original, bool):
            raise OSError(f"Invalid output transaction: {transaction}")
        pth = os.path.abspath(pth)
        if pth not in allowed or pth in seen:
            raise OSError(f"Unexpected target in output transaction: {pth}")
        seen.add(pth)
        if original != (old is not None):
            raise OSError(f"Invalid output transaction: {transaction}")
        if old is not None:
            if not isinstance(old, str):
                raise OSError(f"Invalid output transaction: {transaction}")
            old = os.path.abspath(old)
            name = os.path.basename(old)
            prefix = f".{os.path.basename(pth)}."
            if (
                os.path.dirname(old) != os.path.dirname(pth)
                or not name.startswith(prefix)
                or not name.endswith(".rollback")
            ):
                raise OSError(f"Invalid recovery path: {old}")
        row.update(target=pth, backup=old)
    if transaction != _transactionPath(dat["files"][0]["target"]):
        raise OSError(f"Invalid output transaction: {transaction}")
    return dat


### Restore one backup while retaining it until recovery is complete
def _restoreOutput(old, pth):
    tmp = os.path.join(os.path.dirname(pth), f".{os.path.basename(pth)}.{uuid.uuid4().hex}.restore")
    try:
        _cloneOutput(old, tmp)
        os.replace(tmp, pth)
    finally:
        _removeFile(tmp)


### Remove committed recovery state and report anything retained
def _finishTransaction(transaction, dat, strict):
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
            os.unlink(transaction)
            _syncDir(os.path.dirname(transaction))
        except OSError:
            failed.append(transaction)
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


### Recover one interrupted prepare, publish, or cleanup phase
def _recoverOutputs(transaction, allowed):
    if not os.path.lexists(transaction):
        return
    dat = _readTransaction(transaction, allowed)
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
        for dr in {os.path.dirname(row["target"]) for row in dat["files"]}:
            _syncDir(dr)
        dat["state"] = "recovered"
        _writeTransaction(transaction, dat)
    _finishTransaction(transaction, dat, strict=True)


### Publish one output generation with durable interruption recovery
def _publishOutputs(pairs, recovery=None):
    pairs = [
        (None if tmp is None else os.fspath(tmp), os.path.abspath(os.fspath(pth)))
        for tmp, pth in pairs
    ]
    transaction = _transactionPath(pairs[0][1])
    allowed = [pth for _, pth in pairs] if recovery is None else recovery
    with _outputLock(transaction):
        _recoverOutputs(transaction, allowed)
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
        _writeTransaction(transaction, dat)
        try:
            # Link ordinary outputs and copy only where hard links are unavailable
            for row in rows:
                if row["backup"] is not None:
                    _cloneOutput(row["target"], row["backup"])
            for dr in {os.path.dirname(row["target"]) for row in rows}:
                _syncDir(dr)
            dat["state"] = "publishing"
            _writeTransaction(transaction, dat)
            for tmp, pth in pairs:
                if tmp is None:
                    _removeFile(pth)
                else:
                    os.replace(tmp, pth)
            for dr in {os.path.dirname(row["target"]) for row in rows}:
                _syncDir(dr)
            dat["state"] = "committed"
            _writeTransaction(transaction, dat)
        except BaseException as err:
            try:
                _recoverOutputs(transaction, allowed)
            except OSError as recovery:
                raise recovery from err
            raise
        _finishTransaction(transaction, dat, strict=False)


### Capitalize one prose value without changing case-sensitive paths
def _capitalizeValue(row):
    key, sep, val = row.partition(":")
    if not sep or key in {"Source", "P matrix", "Q matrix", "Q standard errors", "Log file"}:
        return row
    beg = len(val) - len(val.lstrip())
    if beg < len(val) and val[beg].isalpha():
        val = val[:beg] + val[beg].upper() + val[beg + 1 :]
    return key + sep + val


### Write one tab-indented log section
def _writeSection(out, name, rows):
    out.write(f"\n{name}:\n")
    for row in rows:
        out.write(f"\t{_capitalizeValue(row)}\n")


### Atomically save one accepted optimizer state
def saveCheckpoint(pth, P, Q, L, it, mode, seed, source=""):
    import numpy as np

    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    os.makedirs(dr, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(pth)}.", suffix=".tmp", dir=dr)
    try:
        with os.fdopen(fd, "wb") as out:
            dat = {
                "version": np.int64(CHECKPOINT_VERSION),
                "Q": np.ascontiguousarray(Q),
                "likelihood": np.float64(L),
                "iteration": np.int64(it),
                "mode": np.asarray(mode),
                "seed": np.int64(seed),
                "source": np.asarray(source),
            }
            # Projection checkpoints reattach immutable source-bound P on resume
            if mode != "projection":
                dat["P"] = np.ascontiguousarray(P)
            np.savez(out, **dat)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, pth)
        _syncDir(dr)
    except BaseException:
        _removeFile(tmp)
        raise


### Load and validate one optimizer checkpoint
def loadCheckpoint(pth, M, N, K, mode, seed, source=""):
    import numpy as np

    try:
        with np.load(pth, allow_pickle=False) as dat:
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
            if scalar["source"] != source:
                raise ValueError("Checkpoint inputs do not match the analysis")
            if mode != "projection" and "P" not in dat.files:
                raise ValueError("Checkpoint is missing required arrays")
            P = np.ascontiguousarray(dat["P"], dtype=np.float64) if "P" in dat.files else None
            Q = np.ascontiguousarray(dat["Q"], dtype=np.float64)
            L = scalar["likelihood"]
            it = scalar["iteration"]
    except (EOFError, TypeError, zipfile.BadZipFile) as err:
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
    if P is not None:
        p_lo, p_hi = float(np.min(P)), float(np.max(P))
        if not (1e-5 <= p_lo and p_hi <= 1.0 - 1e-5):
            raise ValueError("Checkpoint P estimates are outside their bounds")
    q_lo, q_hi = float(np.min(Q)), float(np.max(Q))
    rows = np.sum(Q, axis=1)
    np.subtract(rows, 1.0, out=rows)
    np.abs(rows, out=rows)
    if not (0.0 <= q_lo and q_hi <= 1.0 and np.max(rows) <= 1e-10):
        raise ValueError("Checkpoint Q estimates are outside the simplex")
    return P, Q, L, it


### Describe the production method settings
def methodInfo(args, use_gpu, mode, check):
    gl = args.beagle is not None
    fixed = args.projection is not None
    dev = "CUDA" if use_gpu else "CPU"
    inp = "Genotype likelihoods" if gl else "Called genotypes"
    progress = "Every accepted iteration" if check == 1 else f"Every {check:,} accepted iterations"
    res = [f"Input: {inp}", f"Mode: {mode.capitalize()}", f"Device: {dev}", f"Progress: {progress}"]
    warm = [
        f"CUDA warm epochs: <= {defaults.HYBRID_WARM_ITERATIONS:,}",
        f"CUDA marker windows: <= {defaults.HYBRID_BATCHES:,}",
    ]
    if args.supervised is None and not fixed:
        res += [
            f"SVD markers: <= {defaults.INITIALIZATION_MARKERS:,}",
            f"SVD power iterations: {defaults.SVD_POWER_ITERATIONS:,}",
            "SVD marker selection: deterministic physical-order midpoints",
        ]
        if use_gpu:
            res += [
                f"SVD workspace: <= {defaults.GPU_SVD_WORKSPACE_BYTES >> 20:,} MiB",
                f"CUDA SVD samples: >= {defaults.GPU_SVD_MIN_SAMPLES:,}",
            ]
        else:
            res.append(f"SVD workspace: <= {defaults.SVD_WORKSPACE_BYTES >> 20:,} MiB")
    if gl:
        res += [
            "Optimizer: posterior-dosage marginal likelihood",
            f"Convergence window: {defaults.LIKELIHOOD_CONVERGENCE_WINDOW:,}",
            f"Trust radius: {defaults.LIKELIHOOD_TRUST_RADIUS}",
            f"Backtracking steps: <= {defaults.LIKELIHOOD_BACKTRACK_STEPS:,}",
            "Likelihood representation: normalized float32",
            "Uniform likelihood triplets: algebraically neutral",
        ]
        if use_gpu:
            res += warm + [
                f"CUDA float32 EM iterations: <= {defaults.gpuLikelihoodIterations(args.K):,}",
                "CUDA float64 polish iterations: "
                f">= {defaults.GPU_LIKELIHOOD_EXACT_POLISH_ITERATIONS:,}",
                "Streamed and resumed CUDA statistics: float64",
            ]
        else:
            res += [
                f"CPU warm epochs: <= {defaults.HYBRID_WARM_ITERATIONS:,}",
                f"CPU marker windows: <= {defaults.HYBRID_BATCHES:,}",
                "CPU tail: observed information with scalar-QN fallback",
            ]
    elif use_gpu:
        prefix = "fixed-P " if fixed else ""
        res += warm + [
            (
                f"CUDA float32 {prefix}SQP iterations: "
                f"<= {defaults.sqpApproximateIterations(args.K, gpu=True):,}"
            ),
            f"CUDA float64 polish iterations: >= {defaults.SQP_EXACT_POLISH_ITERATIONS:,}",
            "Streamed and resumed CUDA statistics: float64",
        ]
    else:
        name = "Projection" if fixed else "CPU"
        approx = "fixed-P SQP" if fixed else "P-statistics"
        res += [
            f"{name} warm-up: shuffled contiguous marker-window QN",
            f"{name} warm epochs: <= {defaults.HYBRID_WARM_ITERATIONS:,}",
            f"{name} marker windows: <= {defaults.HYBRID_BATCHES:,}",
        ]
        if fixed and args.K > 16:
            res.append("CPU fixed-P SQP statistics: float64")
        else:
            res.append(
                f"CPU float32 {approx} eligible iterations: "
                f"<= {defaults.sqpApproximateIterations(args.K):,}"
            )
        if not fixed:
            res.append("CPU float32 streamed-Q statistics: K <= 16")
        res.append(f"CPU float64 polish iterations: >= {defaults.SQP_EXACT_POLISH_ITERATIONS:,}")
    if not gl:
        depth = "Fixed-P SQP/ZAL" if fixed else "SQP/ZAL"
        if fixed:
            ambiguous = "listed allele order trusted" if args.allow_ambiguous else "rejected"
            res.append(f"Annotated projection A/T and C/G variants: {ambiguous}")
        res += [f"{depth} depth: {defaults.ZAL_DEPTH:,}", "ZAL secant history: float32"]
    if args.cv is not None:
        start = (
            "Independent masked SVD/ALS (leakage-free)"
            if args.exact_cv
            else "Full-data P/Q warm start (approximate)"
        )
        entry = "Likelihood-entry" if gl else "Genotype-entry"
        res.append(f"Cross-validation: {entry} masked | {start}")
    if args.bootstrap is not None:
        block = (
            f"{args.bootstrap_block:,} SNPs"
            if args.bootstrap_block is not None
            else f"Average {defaults.BOOT_BLOCK_CM:g} cM from BIM"
        )
        res += [
            f"Bootstrap uncertainty: {args.bootstrap:,} moving-block replicates",
            f"Bootstrap blocks: {block}",
            (
                "Bootstrap layout: Ordered Beagle marker stream"
                if gl
                else "Bootstrap layout: Chromosome-stratified from BIM"
            ),
            f"Bootstrap warm refit iterations: {defaults.BOOT_ITERATIONS:,}",
            "Bootstrap refits: CPU indexed QN from the full-data estimate",
            "Bootstrap storage: fused multiplicities | online Q variance",
        ]
    return res


### Refit and score each entry-masked CV fold
def cvRun(G, P0, Q0, q_nrm0, K, rng, run):
    import numpy as np

    from fastmixture2 import functions, kernels, utils

    n = run["cv"]
    if (P0 is None) != (Q0 is None):
        raise ValueError("CV warm starts require both P and Q")
    hot = P0 is not None
    M, N = kernels.genotypeShape(G)
    gl = kernels.isLikelihood(G)
    metric = "negative log-likelihood" if gl else "error"
    if hot and (P0.shape != (M, K) or Q0.shape != (N, K)):
        raise ValueError("CV warm starts do not match the genotype dimensions")
    scores = np.empty(n)
    outcomes = []
    # One seed defines a disjoint entry assignment shared by every fold
    seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    ts = time()
    start = (
        "Full-data P/Q warm start (approximate)"
        if hot
        else "Independent masked SVD/ALS (leakage-free)"
    )
    print(f"\nCross-validation using {n:,} folds.")
    print(f"CV initialization: {start}.")
    functions.logInfo(run, f"CV initialization: {start}")
    gpu_cv = run.get("gpu", False) and q_nrm0 is not None and (kernels.isPacked(G) or gl)
    P = np.empty_like(P0) if hot else None
    Q = np.empty_like(Q0) if hot else None
    for f in range(n):
        lap = time()
        print(f"Fold {f + 1:,}/{n:,}", end="", flush=True)
        if gpu_cv:
            X = kernels.foldView(G, f, n, seed)
            q_nrm = q_nrm0
        else:
            X, q_nrm = kernels.maskFold(G, f, n, seed, lazy=run.get("gpu", False))
        if np.min(q_nrm) == 0.0:
            raise ValueError("A CV fold leaves a sample without training entries. Reduce --cv")
        if hot:
            np.copyto(P, P0)
            np.copyto(Q, Q0)
        else:
            # Keep exact fold initialization mask-aware while CUDA fits each fold
            P, Q = utils.initializeUnsupervised(X, K, rng, strict=False)
        f_run = dict(run)
        f_run["quiet"] = True
        f_run["host_fold_nrm"] = not gpu_cv
        fit = functions.hybridRun(X, P, Q, q_nrm, None, rng, f_run)
        outcomes.append(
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
        functions.printTiming(f"Fold {f + 1:,}/{n:,}", sec, replace=True)
        functions.logInfo(
            run,
            f"CV fold {f + 1:,}: {metric.capitalize()} {scores[f]:.5f} | {sec:,.1f} s | "
            f"Status: {outcomes[-1]['status']}",
        )
        # Release fold-sized storage before constructing the next mask
        del fit, X, q_nrm
        if not hot:
            del P, Q

    avg, std = np.mean(scores), np.std(scores)
    sec = time() - ts
    print(f"Cross-validation {metric} (SD): {avg:.5f} ({std:.5f})")
    functions.logInfo(run, f"Cross-validation elapsed: {sec:,.1f} s")
    failed = [entry for entry in outcomes if not entry["conv"]]
    if failed:
        detail = ", ".join(f"{entry['fold']} ({entry['status']})" for entry in failed)
        message = f"CV folds without convergence: {detail}"
        print(message)
        functions.logInfo(run, message)
    return {"avg": avg, "std": std, "metric": metric, "folds": outcomes, "conv": not failed}


### Validate command-line arguments before creating analysis state
def _validateArgs(args, use_gpu):
    if args.K <= 1:
        raise ValueError("Please select K > 1")
    if args.threads <= 0:
        raise ValueError("Please select at least one thread")
    if args.seed < 0 or args.seed > (1 << 63) - 1:
        raise ValueError("Please select a seed from 0 through 9,223,372,036,854,775,807")
    if args.iter <= 0:
        raise ValueError("Please select at least one optimizer iteration")
    if not (0.0 <= args.tole < float("inf")) or not (0.0 <= args.cv_tole < float("inf")):
        raise ValueError("Likelihood tolerances must be finite and non-negative")
    if args.supervised is not None and args.projection is not None:
        raise ValueError("Choose either supervised or projection mode")
    if args.supervised is not None and args.K > 255:
        raise ValueError("Supervised estimation currently supports K <= 255")
    if args.allow_ambiguous and args.projection is None:
        raise ValueError("--allow-ambiguous requires --projection")
    if use_gpu and not 2 <= args.K <= 16:
        raise ValueError("--gpu currently supports K=2..16")
    if args.bfile is not None and args.K > defaults.SQP_MAX_COMPONENTS:
        raise ValueError(
            f"Called-genotype estimation currently supports K <= {defaults.SQP_MAX_COMPONENTS:,}"
        )
    if use_gpu and args.bfile is not None and args.genotype_storage == "decoded":
        raise ValueError("--gpu requires packed genotype storage")
    if args.beagle is not None and args.genotype_storage != "auto":
        raise ValueError("--genotype-storage applies only to PLINK input")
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
    elif args.bootstrap_block is not None:
        raise ValueError("--bootstrap-block requires --bootstrap")
    if args.bootstrap_block is not None and args.bootstrap_block <= 0:
        raise ValueError("Bootstrap block length must be positive")
    if args.resume is not None and not os.path.isfile(args.resume):
        raise FileNotFoundError(args.resume)
    for pth in (args.supervised, args.projection):
        if pth is not None and not os.path.isfile(pth):
            raise FileNotFoundError(pth)
    if args.bfile is not None:
        for ext in ("bed", "bim", "fam"):
            pth = f"{args.bfile}.{ext}"
            if not os.path.isfile(pth):
                raise FileNotFoundError(pth)
    elif not os.path.isfile(args.beagle):
        raise FileNotFoundError(args.beagle)


### Scope temporary resources around one ancestry analysis
def main(args):
    with ExitStack() as stack:
        return _run(args, stack)


### Validate arguments and run one ancestry analysis
def _run(args, stack):
    # Apply every native thread limit before importing NumPy or compiled kernels
    from fastmixture2.main import setThreads

    setThreads(args.threads)
    use_gpu = args.gpu
    gl = args.beagle is not None
    _validateArgs(args, use_gpu)
    if use_gpu:
        # Fail before input identity checks or biobank-scale data I/O
        from fastmixture2 import gpu

        gpu._loadCupy()
    src_key = inputKey(args)
    mode = (
        "supervised"
        if args.supervised is not None
        else "projection"
        if args.projection is not None
        else "unsupervised"
    )
    dev = "GPU" if use_gpu else "CPU"
    check = defaults.LIKELIHOOD_PROGRESS_INTERVAL if gl else defaults.GENOTYPE_PROGRESS_INTERVAL
    stem = f"{args.out}.K{args.K}.s{args.seed}"
    q_path, p_path = f"{stem}.Q", f"{stem}.P"
    se_path, log_path = f"{stem}.Q_se", f"{stem}.log"
    save_p = not args.no_freqs and args.projection is None
    cache = f"{args.out}.gl.npy" if args.save_gl_cache else args.gl_cache
    _validatePaths(args, q_path, p_path, se_path, log_path, cache)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    transaction = _transactionPath(q_path)
    with _outputLock(transaction):
        # Recover every output a preceding run could have grouped with this Q
        _recoverOutputs(transaction, (q_path, p_path, se_path, log_path))
    ts0 = time()
    log_tmp = _stagePath(stack, log_path)
    print("------------------------------------------------------")
    print(f"fastmixture2 v{__version__}")
    print(f"{mode.capitalize()} mode")
    print(f"K={args.K:,}, seed={args.seed:,}, threads={args.threads:,}, device={dev}")
    print("------------------------------------------------------\n")
    runtime = []

    # Record user options and production settings
    with open(log_tmp, "w") as log:
        log.write(f"fastmixture2 v{__version__}\n")
        log.write(f"Time: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
        log.write(f"Directory: {os.getcwd()}\n")
        rows = []
        for key, value in vars(args).items():
            option = key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    rows.append(f"--{option}")
            elif value is not None and not (key == "cv_tole" and args.cv is None):
                rows.append(f"--{option} {value}")
        _writeSection(log, "Options", rows)
        _writeSection(log, "Method", methodInfo(args, use_gpu, mode, check))
    import numpy as np

    from fastmixture2 import functions, kernels, utils

    # Load genotypes or likelihoods in the selected storage layout
    src = args.beagle if gl else f"{args.bfile}.bed"
    print("Reading data...", end="", flush=True)
    ts = time()
    rng = np.random.default_rng(args.seed)
    p_info = args.projection is not None and utils.projectionAnnotated(args.projection)
    if args.allow_ambiguous and not p_info:
        raise ValueError("--allow-ambiguous requires an annotated --projection file")
    need_v = gl and (p_info or (args.write_info and save_p))
    v_meta = (
        stack.enter_context(tempfile.TemporaryFile(mode="w+b", buffering=8 * 1024 * 1024))
        if need_v
        else None
    )
    if gl:
        G, q_nrm, M, N, cached = utils.readBeagle(args.beagle, cache, v_meta)
    else:
        layout = "packed" if use_gpu and args.genotype_storage == "auto" else args.genotype_storage
        G, q_nrm, M, N = utils.readPlink(args.bfile, packed=layout)
        cached = False
    if not gl:
        v_src = {"bfile": args.bfile}
    elif v_meta is not None and not cached:
        v_src = {"meta": v_meta}
    else:
        v_src = {"beagle": args.beagle}
    if kernels.isLikelihood(G):
        storage = (
            "memory-mapped float32 likelihood cache"
            if kernels.isMemoryMapped(G)
            else "in-memory float32 likelihoods"
        )
        if cached:
            storage += " (reused)"
    else:
        storage = "packed 2-bit" if kernels.isPacked(G) else "decoded uint8"
    if kernels.isMemoryMapped(G) and not kernels.isLikelihood(G):
        storage = f"memory-mapped {storage}"
    sec = time() - ts
    loaded = "Loaded Beagle file." if gl else "Loaded PLINK files."
    functions.printTiming(loaded, sec, replace=True)
    print(f"Data size: {N:,} samples, {M:,} SNPs.")
    with open(log_tmp, "a") as log:
        _writeSection(
            log,
            "Data",
            (f"Source: {src}", f"Matrix: {M:,} SNPs x {N:,} samples", f"Storage: {storage}"),
        )
    if np.min(q_nrm) == 0.0:
        raise ValueError("At least one sample has no observed genotypes")
    if args.cv is not None and args.cv > int(np.sum(q_nrm) / 2.0):
        raise ValueError("CV folds exceed the number of observed genotypes")
    if args.supervised is None and args.projection is None and args.K > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    if args.bootstrap is None:
        boot_h, boot_chrom = None, None
    else:
        boot_h, boot_chrom = utils.bootBlock(args.bfile, M, args.bootstrap_block)

    print("\nInitialization and warm-up:")
    resumed = None
    pops = None
    if args.resume is not None:
        resumed = loadCheckpoint(args.resume, M, N, args.K, mode, args.seed, src_key)
        print(f"Resumed checkpoint at iteration {resumed[3]:,}.")
        runtime.append(f"Checkpoint: resumed at iteration {resumed[3]:,}")

    # Initialize the requested analysis mode
    if args.supervised is not None:
        ts = time()
        rows = utils.sampleRows(bfile=args.bfile, beagle=args.beagle)
        y, info = utils.readSupervision(args.supervised, N, rows)
        if np.min(y) < 0 or np.max(y) > args.K:
            raise ValueError("Supervision labels must be integers from 0 through K")
        y = y.astype(np.uint8)
        fixed = int(np.sum(y > 0))
        if fixed == 0:
            raise ValueError("Supervised estimation requires at least one reference sample")

        z = np.unique(y[y > 0])
        z -= 1

        if resumed is None:
            P = rng.random(size=(M, args.K))
            Q = rng.random(size=(N, args.K))
            P[:, z] = 0.0
            kernels.initP(G, P, y)
            kernels.initQ(Q, y)
        else:
            P, Q = resumed[:2]
            kernels.superQ(Q, y)
        del z
        sec = time() - ts
        functions.printTiming("Supervised initialization.", sec)
        meta = "FID/IID validated" if info else "sample order assumed"
        print(f"Sample metadata: {meta}.")
        runtime.append(
            f"Supervised initialization: {sec:,.1f} s | {fixed:,}/{N:,} fixed samples | {meta}"
        )
    elif args.projection is not None:
        ts = time()
        rows = utils.variantRows(**v_src)
        P0, flips, ambiguous, pops = utils.readProjection(
            args.projection, M, args.K, rows, args.allow_ambiguous
        )
        np.clip(P0, 1e-5, 1.0 - 1e-5, out=P0)

        if resumed is None:
            P = P0
            Q = rng.random(size=(N, args.K))
            np.clip(Q, 1e-5, 1.0 - 1e-5, out=Q)
            Q /= np.sum(Q, axis=1, keepdims=True)
        else:
            P1, Q = resumed[:2]
            if P1 is not None and not np.allclose(P1, P0, atol=1e-12, rtol=0.0):
                raise ValueError("Checkpoint frequencies do not match --projection")
            P = P0
        del P0
        sec = time() - ts
        functions.printTiming("Projection initialization.", sec)
        if flips is None:
            meta = "variant order assumed"
        else:
            meta = f"variants validated ({flips:,} flipped"
            if ambiguous:
                meta += f", {ambiguous:,} strand-ambiguous trusted"
            meta += ")"
        print(f"\nVariant metadata: {meta}.\n")
        runtime.append(
            f"Projection initialization: {sec:,.1f} s | P matrix {args.projection} | {meta}"
        )
    else:
        # Use the real-data-selected randomized-SVD/ALS initializer
        if resumed is None:
            print("SVD/ALS initialization.", end="", flush=True)
            ts = time()
            if use_gpu and N >= defaults.GPU_SVD_MIN_SAMPLES:
                from fastmixture2 import gpu

                P, Q = gpu.initializeUnsupervised(G, args.K, rng)
            else:
                P, Q = utils.initializeUnsupervised(G, args.K, rng)
            sec = time() - ts
            functions.printTiming("SVD/ALS initialization.", sec, replace=True)
            runtime.append(f"SVD/ALS initialization: {sec:,.1f} s")
        else:
            P, Q = resumed[:2]
        y = None

    # Pooled packed frequencies are only needed by SVD/ALS initialization
    if kernels.isPacked(G):
        G.pop("freq", None)

    # Reject a source generation changed during parsing or initialization
    if inputKey(args) != src_key:
        raise ValueError("Analysis inputs changed while reading")

    # Build the single maintained optimizer configuration
    run = {
        "iter": args.iter,
        "tole": args.tole,
        "check": check,
        "gpu": use_gpu,
        "log": runtime.append,
    }
    if resumed is not None:
        if not use_gpu:
            like = kernels.loglikeMissing if np.min(q_nrm) < 2.0 * float(M) else kernels.loglike
            L_resume = like(G, P, Q)
            if not np.isfinite(L_resume):
                raise ValueError("Checkpoint estimates have a non-finite data likelihood")
            # CPU acceptance starts from the recomputed exact data objective
            run["L0"] = L_resume
        # CUDA scores resumed estimates after their single host-to-device transfer
        run["off"] = resumed[3]
    ckpt = args.checkpoint or args.resume
    if ckpt is not None:
        ### Persist the latest accepted optimizer state
        def saveAccepted(P1, Q1, L, it):
            if inputKey(args) != src_key:
                raise ValueError("Analysis inputs changed during optimization")
            saveCheckpoint(ckpt, P1, Q1, L, it, mode, args.seed, src_key)

        run["save"] = saveAccepted

    # Run fixed-P projection or joint P/Q estimation
    if args.projection is not None:
        res = functions.hybridRun(G, P, Q, q_nrm, None, rng, run, fixed=True)
    else:
        res = functions.hybridRun(G, P, Q, q_nrm, y, rng, run)

        # Refit isolated entry-masked folds from scalable or exact starts
        if args.cv is not None:
            cv_run = dict(run)
            for key in ("save", "L0", "off"):
                cv_run.pop(key, None)
            cv_run["tole"] = args.cv_tole
            cv_run["cv"] = args.cv
            cv_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x4356]))
            P0, Q0 = (None, None) if args.exact_cv else (P, Q)
            cv_res = cvRun(G, P0, Q0, q_nrm, args.K, cv_rng, cv_run)

    # Refit moving-block replicates from the full-data estimate
    Q_se = None
    if args.bootstrap is not None:
        boot_run = {
            "boot": args.bootstrap,
            "block": boot_h,
            "chrom": boot_chrom,
            "fixed": args.projection is not None,
            "log": runtime.append,
        }
        boot_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x4253]))
        boot_y = None if args.projection is not None else y
        Q_se = functions.bootRun(G, P, Q, boot_y, boot_rng, boot_run)

    # Save estimates in physical input order
    q_tmp = _stagePath(stack, q_path)
    q_rows = utils.sampleRows(bfile=args.bfile, beagle=args.beagle) if args.write_info else None
    utils.saveQ(q_tmp, Q, rows=q_rows, pops=pops)
    se_tmp = None
    if Q_se is not None:
        se_tmp = _stagePath(stack, se_path)
        se_rows = (
            utils.sampleRows(bfile=args.bfile, beagle=args.beagle) if args.write_info else None
        )
        utils.saveQ(se_tmp, Q_se, rows=se_rows, pops=pops)
    p_tmp = None
    if save_p:
        p_tmp = _stagePath(stack, p_path)
        p_rows = utils.variantRows(**v_src) if args.write_info else None
        utils.saveP(p_tmp, P, rows=p_rows)

    t_tot = time() - ts0
    t_min = int(t_tot // 60)
    t_sec = int(t_tot - t_min * 60)
    # Append final convergence and output details
    with open(log_tmp, "a") as log:
        _writeSection(log, "Runtime", runtime)
        rows = [f"Final log-likelihood: {res['like']:,.1f}"]
        if args.cv is not None:
            cv_name = cv_res.get("metric", "error").capitalize()
            rows += [
                f"Cross-validation {cv_name}: {cv_res['avg']:.5f}",
                f"Cross-validation SD: {cv_res['std']:.5f}",
            ]
        if Q_se is not None:
            rows += [
                f"Bootstrap replicates: {args.bootstrap:,}",
                f"Mean Q standard error: {Q_se.mean():.6f}",
            ]
        rows += [
            f"Status: {res['status']}",
            f"Iterations: {res['iter']:,}",
            f"Elapsed: {t_min:,}m{t_sec}s",
        ]
        _writeSection(log, "Results", rows)
        rows = [f"Q matrix: {q_path}"]
        if Q_se is not None:
            rows.append(f"Q standard errors: {se_path}")
        if save_p:
            rows.append(f"P matrix: {p_path}")
        if args.write_info:
            info = "FID/IID in Q"
            if save_p:
                info += " and SNP/A1/A2 in P"
            rows.append(f"Identifiers: {info}")
        rows.append(f"Log file: {log_path}")
        _writeSection(log, "Output", rows)

    # Reject a memory-mapped source generation changed during a long fit
    if inputKey(args) != src_key:
        raise ValueError("Analysis inputs changed during optimization")
    pairs = [(q_tmp, q_path)]
    pairs.append((se_tmp, se_path))
    pairs.append((p_tmp, p_path))
    pairs.append((log_tmp, log_path))
    _publishOutputs(pairs, (q_path, p_path, se_path, log_path))
    print(f"\nTotal elapsed time: {t_min:,}m{t_sec}s")
    print(f"Saved Q matrix as {q_path}")
    if Q_se is not None:
        print(f"Saved Q standard errors as {se_path}")
    if save_p:
        print(f"Saved P matrix as {p_path}")
