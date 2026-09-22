"""Genomic input and randomized-SVD/ALS initialization."""

__author__ = "Jonas Meisner"

import fcntl
import gzip
import hashlib
import json
import os
import stat
import struct
import tempfile
import zlib
from contextlib import ExitStack, nullcontext, suppress
from os.path import getsize

import numpy as np

from fastmixture2 import defaults, shared, svd
from fastmixture2.kernels import (
    genotypeShape,
    isFoldMasked,
    isLikelihood,
    isPacked,
    likelihoodData,
    packedGenotypes,
)

_BASE_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
_KERNEL_DIMENSION_LIMIT = np.iinfo(np.int32).max


### Check native and CUDA dimension limits
def _validateDimensions(M, N):
    if M <= 0 or N <= 0:
        raise ValueError("Genotype dimensions must be positive")
    if M > _KERNEL_DIMENSION_LIMIT or N > _KERNEL_DIMENSION_LIMIT:
        raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")


### Count and validate one PLINK metadata table
def _plinkRowCount(pth, fields, name):
    n = 0
    try:
        with open(pth, "r", buffering=1024 * 1024) as src:
            for i, line in enumerate(src, start=1):
                if len(line.split(None, fields)) != fields:
                    raise ValueError(f"Invalid {name} row {i}")
                n += 1
    except UnicodeDecodeError as err:
        raise ValueError(f"Invalid text encoding in PLINK .{name.lower()} file") from err
    return n


### Read and validate one SNP-major PLINK dataset
def readPlink(bfile, packed="auto"):
    if packed not in ("auto", "packed", "decoded", True, False):
        raise ValueError("Genotype storage must be auto, packed, or decoded")

    N = _plinkRowCount(f"{bfile}.fam", 6, "FAM")
    if N == 0:
        raise ValueError("PLINK .fam file contains no samples")
    L = (N + 3) // 4

    bed = f"{bfile}.bed"
    with open(bed, "rb") as src:
        if src.read(3) != b"\x6c\x1b\x01":
            raise ValueError("Invalid SNP-major PLINK .bed file")
    n_byte = getsize(bed) - 3
    if n_byte % L != 0:
        raise ValueError("PLINK .bed size does not match the .fam sample count")
    M = n_byte // L
    if M == 0:
        raise ValueError("PLINK .bed file contains no markers")
    _validateDimensions(M, N)
    m_bim = _plinkRowCount(f"{bfile}.bim", 6, "BIM")
    if m_bim != M:
        raise ValueError("PLINK .bim marker count does not match the .bed file")

    # Decode only below the measured memory/runtime crossover
    pack = packed is True or packed == "packed"
    if packed == "auto":
        pack = M * N >= defaults.PACKED_THRESHOLD_BYTES
    mapped = pack and n_byte >= defaults.MEMMAP_THRESHOLD_BYTES
    if mapped:
        B = np.memmap(bed, mode="r", dtype=np.uint8, offset=3, shape=(M, L), order="C")
    else:
        with open(bed, "rb") as src:
            src.seek(3)
            B = np.fromfile(src, dtype=np.uint8).reshape(M, L)

    if pack:
        q_nrm = np.empty(N)
        f = np.empty(M, dtype=np.float32)
        shared.inspectPackedRows(B, f, q_nrm, N, -1.0)
        G = packedGenotypes(B, N, mapped=mapped)
        G["freq"] = f
    else:
        q_nrm = np.zeros(N)
        G = np.empty((M, N), dtype=np.uint8)
        shared.expandPacked(B, G, q_nrm)
    return G, q_nrm, M, N


### Select a marker block and physical chromosome segments
def bootBlock(bfile, M, block=None):
    if block is not None and not 1 <= block <= M:
        raise ValueError("Bootstrap block length must be within 1..M")
    if bfile is None:
        if block is None:
            raise ValueError("Beagle bootstrap requires --bootstrap-block in SNPs")
        return block, None

    chrom = []
    seen = set()
    key = None
    start = 0
    first = last = prev = 0.0
    count = 0
    span = 0.0
    n_int = 0
    with open(f"{bfile}.bim") as src:
        for i, line in enumerate(src, start=1):
            row = line.split()
            if not row:
                raise ValueError(f"Invalid BIM row {i}")
            curr = row[0]
            if curr != key:
                if curr in seen:
                    raise ValueError("PLINK .bim chromosomes are not contiguous")
                if key is not None:
                    chrom.append((start, count))
                    if block is None and last > first:
                        span += last - first
                        n_int += count - start - 1
                seen.add(curr)
                key, start = curr, count
            if block is None and len(row) < 3:
                raise ValueError("PLINK .bim lacks genetic-map positions. Use --bootstrap-block")
            if block is None:
                try:
                    cm = float(row[2])
                except ValueError as err:
                    raise ValueError(
                        "PLINK .bim has invalid genetic-map positions. Use --bootstrap-block"
                    ) from err
                if not np.isfinite(cm):
                    raise ValueError(
                        "PLINK .bim has invalid genetic-map positions. Use --bootstrap-block"
                    )
                if count == start:
                    first = last = prev = cm
                else:
                    if cm < prev:
                        raise ValueError(
                            "PLINK .bim genetic positions are not sorted. Use --bootstrap-block"
                        )
                    last = prev = cm
            count += 1

    if key is not None:
        chrom.append((start, count))
        if block is None and last > first:
            span += last - first
            n_int += count - start - 1
    if count != M:
        raise ValueError("PLINK .bim marker count does not match the genotype matrix")
    if block is None:
        if span <= 0.0 or n_int == 0:
            raise ValueError("PLINK .bim lacks a genetic map. Use --bootstrap-block in SNPs")
        block = round(1.0 + defaults.BOOT_BLOCK_CM * n_int / span)
        block = min(M, max(1, block))
    return block, tuple(chrom)


### Stream byte tokens without copying an unused likelihood payload
def _byteFields(line, limit=None):
    n = len(line)
    i = 0
    count = 0
    while i < n:
        while i < n and line[i] <= 32:
            i += 1
        if i == n:
            return
        j = i + 1
        while j < n and line[j] > 32:
            j += 1
        yield line[i:j]
        count += 1
        if count == limit:
            return
        i = j


### Validate one ANGSD Beagle sample header
def _beagleSamples(header, names=False):
    if not names:
        try:
            header.decode()
        except UnicodeDecodeError as err:
            raise ValueError("Invalid text encoding in ANGSD Beagle header") from err
    fields = iter(_byteFields(header))
    try:
        for _ in range(3):
            next(fields)
    except StopIteration as err:
        raise ValueError("Invalid ANGSD Beagle header") from err

    labels = []
    N = 0
    while True:
        try:
            a = next(fields)
        except StopIteration:
            break
        try:
            b, c = next(fields), next(fields)
        except StopIteration as err:
            raise ValueError("Invalid ANGSD Beagle header") from err
        if a != b or a != c:
            raise ValueError("Beagle sample labels must occur in triplets")
        if names:
            try:
                labels.append(a.decode())
            except UnicodeDecodeError as err:
                raise ValueError("Invalid text encoding in ANGSD Beagle header") from err
        N += 1
    if N == 0:
        raise ValueError("Invalid ANGSD Beagle header")
    return labels if names else N


### Describe the Beagle source used to validate a binary cache
def _beagleKey(beagle):
    # Validate cache identity without rereading the compressed source
    st = os.stat(beagle)
    key = {
        "version": defaults.LIKELIHOOD_CACHE_VERSION,
        "source": os.path.realpath(beagle),
        "device": st.st_dev,
        "inode": st.st_ino,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
    }
    return key


### Describe the cache generation authenticated by its metadata
def _likelihoodCacheKey(cache):
    st = os.stat(cache)
    return {
        "cache_device": st.st_dev,
        "cache_inode": st.st_ino,
        "cache_size": st.st_size,
        "cache_mtime_ns": st.st_mtime_ns,
        "cache_ctime_ns": st.st_ctime_ns,
    }


### Open a valid three-likelihood cache when available
def _openLikelihoodCache(cache, key):
    if cache is None:
        return None
    meta = f"{cache}.json"
    try:
        with open(meta, "r") as src:
            saved = json.load(src)
        if not isinstance(saved, dict):
            return None
        if any(saved.get(name) != value for name, value in key.items()):
            return None
        if any(saved.get(name) != value for name, value in _likelihoodCacheKey(cache).items()):
            return None
        M, N = int(saved["markers"]), int(saved["samples"])
        _validateDimensions(M, N)
        L = np.load(cache, mmap_mode="r", allow_pickle=False)
    except (EOFError, FileNotFoundError, KeyError, OSError, TypeError, ValueError):
        return None
    if not isinstance(L, np.ndarray):
        close = getattr(L, "close", None)
        if close is not None:
            close()
        return None
    shape = (M, N, 3)

    # Matching metadata identifies the validated cache generation
    if L.dtype != np.float32 or L.shape != shape or not L.flags.c_contiguous:
        return None
    return L


### Reuse pooled frequencies from the matching cache generation
def _readFrequencyCache(cache, M, key):
    pth = f"{cache}.freq.npy"
    try:
        with open(f"{cache}.json") as src:
            saved = json.load(src)
        if any(saved.get(name) != val for name, val in key.items()):
            return None
        freq = saved.get("frequencies", {})
        if freq.get("version") != defaults.LIKELIHOOD_FREQUENCY_VERSION:
            return None
        if any(freq.get(name) != val for name, val in _likelihoodCacheKey(pth).items()):
            return None
        f = np.load(pth, mmap_mode="r", allow_pickle=False)
        if not isinstance(f, np.ndarray):
            f.close()
            return None
        if f.dtype != np.float32 or f.shape != (M,):
            return None

        # Accept the empty-marker sentinel or frequencies in [0, 1]
        if not np.all(np.isfinite(f)) or np.any((f != -1.0) & ((f < 0.0) | (f > 1.0))):
            return None
        return np.array(f, copy=True)
    except (OSError, EOFError, ValueError, TypeError, AttributeError):
        return None


### Save optional pooled frequencies without changing the likelihood payload
def _saveFrequencyCache(G, f):
    info = G.get("frequency_cache") if isLikelihood(G) else None
    if info is None or isFoldMasked(G):
        return
    cache, key = info
    pth = f"{cache}.freq.npy"
    tmp = None
    try:
        with _likelihoodCacheLock(cache):
            if _likelihoodCacheKey(cache) != key:
                return
            with open(f"{cache}.json") as src:
                saved = json.load(src)
            if any(saved.get(name) != val for name, val in key.items()):
                return
            if _readFrequencyCache(cache, f.size, key) is not None:
                return
            dr = os.path.dirname(os.path.abspath(pth))
            fd, tmp = tempfile.mkstemp(prefix=".fastmixture2-freq-", dir=dr)
            with os.fdopen(fd, "wb") as out:
                np.save(out, f, allow_pickle=False)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, pth)
            tmp = None
            if _likelihoodCacheKey(cache) != key:
                return
            saved["frequencies"] = {
                "version": defaults.LIKELIHOOD_FREQUENCY_VERSION,
                **_likelihoodCacheKey(pth),
            }
            _writeLikelihoodMeta(cache, saved)
    except (OSError, ValueError, TypeError, AttributeError):

        # Frequency reuse is optional even when an existing cache is read-only
        pass
    finally:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)


### Name a stable lock beside the target's resolved parent directory
def lockPath(pth):
    dr, name = os.path.split(os.path.abspath(pth))
    dr = os.path.realpath(dr)
    key = hashlib.sha256(os.fsencode(os.path.join(dr, name))).hexdigest()
    return os.path.join(dr, ".fastmixture2.locks", key)


### Hold an exclusive lock without unlinking its shared inode
def fileLock(pth):
    dr = os.path.dirname(os.path.abspath(pth))
    if os.path.basename(dr) == ".fastmixture2.locks":
        os.makedirs(os.path.dirname(dr), exist_ok=True)
        with suppress(FileExistsError):
            os.mkdir(dr, 0o700)
        st = os.lstat(dr)
        if (
            not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.geteuid()
            or stat.S_IMODE(st.st_mode) & 0o077
        ):
            raise OSError("Locks require a private directory owned by this user")
    with ExitStack() as stack:
        fd = os.open(pth, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        stack.callback(os.close, fd)
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_nlink != 1
            or st.st_uid != os.geteuid()
            or stat.S_IMODE(st.st_mode) & 0o077
        ):
            raise OSError("Locks must be private regular files")
        fcntl.flock(fd, fcntl.LOCK_EX)
        stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
        return stack.pop_all()


### Serialize cache validation and replacement across local processes
def _likelihoodCacheLock(cache):
    return fileLock(lockPath(cache))


### Atomically record one completed likelihood-cache description
def _writeLikelihoodMeta(cache, key):
    meta = f"{cache}.json"
    dr = os.path.dirname(os.path.abspath(meta))
    fd, tmp = tempfile.mkstemp(prefix=".fastmixture2-gl-", dir=dr)
    try:
        key = {**key, **_likelihoodCacheKey(cache)}
        with os.fdopen(fd, "w") as out:
            json.dump(key, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, meta)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


### Parse one Beagle marker in counted-allele order
def _beagleVariant(line, i):
    fields = tuple(_byteFields(line, 3))
    if len(fields) < 3:
        raise ValueError(f"Invalid Beagle marker row {i}")
    return fields[0], fields[2].upper(), fields[1].upper()


### Spool one compact Beagle marker row
def _writeBeagleVariant(out, line, i):
    row = _beagleVariant(line, i)
    try:
        for val in row:
            val.decode()
    except UnicodeDecodeError as err:
        raise ValueError(f"Invalid text encoding on Beagle marker row {i}") from err
    out.write(b"\t".join(row) + b"\n")


### Write one fixed-size NumPy likelihood-cache header
def _writeLikelihoodHeader(out, M, N):
    # Reserve header space for the final marker count
    pre = np.lib.format.magic(2, 0)
    n = defaults.LIKELIHOOD_CACHE_HEADER_BYTES - len(pre) - 4
    hdr = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
        "fortran_order": False,
        "shape": (M, N, 3),
    }
    dat = repr(hdr).encode("latin1")
    if len(dat) + 1 > n:
        raise ValueError("Likelihood cache dimensions exceed the reserved NumPy header")
    out.seek(0)
    out.write(pre)
    out.write(struct.pack("<I", n))
    out.write(dat)
    out.write(b" " * (n - len(dat) - 1))
    out.write(b"\n")


### Parse one Beagle stream into fixed-header binary storage
def _writeBeagleData(beagle, out, meta=None):
    with gzip.open(beagle, "rb") as src:
        N = _beagleSamples(src.readline())
        _validateDimensions(1, N)
        rows = max(1, defaults.LIKELIHOOD_PARSE_BLOCK_BYTES // (12 * N))
        X = np.empty((rows, N, 3), dtype=np.float32)
        support = np.zeros(N, dtype=np.uint8)
        _writeLikelihoodHeader(out, 0, N)
        M = 0
        for line in src:
            if M == _KERNEL_DIMENSION_LIMIT:
                raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")
            i = M % rows
            if shared.parseLikelihoodLine(X[i], line, support):
                raise ValueError(f"Invalid Beagle likelihoods on marker row {M + 2}")
            if meta is not None:
                _writeBeagleVariant(meta, line, M + 2)
            M += 1
            if M % rows == 0:
                X.tofile(out)
        if M == 0:
            raise ValueError("Beagle input contains no markers")
        if np.min(support) == 0:
            raise ValueError("At least one sample has no informative genotype likelihoods")
        if M % rows:
            X[: M % rows].tofile(out)
        _writeLikelihoodHeader(out, M, N)
    return M, N


### Parse Beagle input into temporary binary storage
def _temporaryBeagle(beagle, meta=None):
    with tempfile.TemporaryFile(prefix=".fastmixture2-gl-", buffering=0) as out:
        M, N = _writeBeagleData(beagle, out, meta)
        out.flush()
        L = np.memmap(
            out,
            mode="r",
            dtype=np.float32,
            offset=defaults.LIKELIHOOD_CACHE_HEADER_BYTES,
            shape=(M, N, 3),
        )
        if L.nbytes < defaults.MEMMAP_THRESHOLD_BYTES:
            L = np.array(L, copy=True, order="C")
        return L, M, N


### Parse one Beagle file into an atomic cache in a single pass
def _cacheBeagle(beagle, cache, meta=None):
    dr = os.path.dirname(os.path.abspath(cache))
    os.makedirs(dr, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".fastmixture2-gl-", dir=dr)
    try:
        with os.fdopen(fd, "w+b", buffering=0) as out:
            M, N = _writeBeagleData(beagle, out, meta)
            out.flush()
            os.fsync(out.fileno())

        # Remove old metadata before replacing the cache
        with suppress(FileNotFoundError):
            os.unlink(f"{cache}.json")
        os.replace(tmp, cache)
        tmp = None
        return np.load(cache, mmap_mode="r", allow_pickle=False), M, N
    except BaseException:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)
        raise


### Read one gzipped ANGSD Beagle dataset with an optional cache
def readBeagle(beagle, cache=None, meta=None):
    try:
        if meta is not None:
            meta.seek(0)
            meta.truncate()

        lock = nullcontext() if cache is None else _likelihoodCacheLock(cache)
        with lock:
            src_key = _beagleKey(beagle)
            L = _openLikelihoodCache(cache, src_key)
            cached = L is not None
            if L is None:
                if cache is None:
                    L, M, N = _temporaryBeagle(beagle, meta)
                else:
                    L, M, N = _cacheBeagle(beagle, cache, meta)
                if cache is not None:
                    _writeLikelihoodMeta(cache, {**src_key, "markers": M, "samples": N})
            else:
                M, N = L.shape[:2]
            freq, freq_key = None, None
            if cache is not None:
                freq_key = _likelihoodCacheKey(cache)
                freq = _readFrequencyCache(cache, M, freq_key)

            # Detect replacement during cache validation or parsing
            if _beagleKey(beagle) != src_key:
                raise ValueError("Beagle input changed while reading")
        if meta is not None:
            meta.seek(0)
        G = likelihoodData(L, mapped=isinstance(L, np.memmap), check=False)
        if cache is not None:
            G["frequency_cache"] = (cache, freq_key)
        if freq is not None:
            G["freq"] = freq
        q_nrm = np.full(N, 2.0 * M)
        return G, q_nrm, M, N, cached
    except (EOFError, gzip.BadGzipFile, zlib.error) as err:
        raise ValueError("Invalid compressed Beagle file") from err


### Read the first nonempty text row and its physical line number
def _textHeader(pth):
    with open(pth, "r", buffering=1024 * 1024) as src:
        for i, line in enumerate(src, start=1):
            fields = line.split()
            if fields:
                return fields, i
    raise ValueError(f"No data found in {pth}")


### Stream FID/IID in physical genotype sample order
def sampleRows(bfile=None, beagle=None):
    if (bfile is None) == (beagle is None):
        raise ValueError("Sample metadata require exactly one genotype source")
    if bfile is not None:
        pth = f"{bfile}.fam"
        with open(pth, "r", buffering=1024 * 1024) as src:
            for i, line in enumerate(src, start=1):
                fields = line.split()
                if len(fields) < 2:
                    raise ValueError(f"Invalid FAM row {i}")
                yield fields[0], fields[1]
        return

    with gzip.open(beagle, "rb") as src:
        labels = _beagleSamples(src.readline(), names=True)
    for label in labels:
        yield label, label


### Stream SNP and counted-allele metadata in physical marker order
def variantRows(bfile=None, beagle=None, meta=None):
    if sum(src is not None for src in (bfile, beagle, meta)) != 1:
        raise ValueError("Variant metadata require exactly one genotype source")
    if bfile is not None:
        pth = f"{bfile}.bim"
        with open(pth, "r", buffering=1024 * 1024) as src:
            for i, line in enumerate(src, start=1):
                fields = line.split()
                if len(fields) < 6:
                    raise ValueError(f"Invalid BIM row {i}")
                yield fields[1], fields[4].upper(), fields[5].upper()
        return

    if meta is not None:
        meta.seek(0)
        for i, line in enumerate(meta, start=1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"Invalid cached Beagle marker row {i}")
            yield tuple(field.decode() for field in fields)
        return

    with gzip.open(beagle, "rb") as src:
        _beagleSamples(src.readline())
        for i, line in enumerate(src, start=2):

            # Beagle counts allele2. PLINK counts A1
            yield tuple(field.decode() for field in _beagleVariant(line, i))


### Resolve one frequency row against the target counted allele
def _alleleFlip(t_a1, t_a2, p_a1, p_a2):
    t1, t2 = t_a1.upper(), t_a2.upper()
    p1, p2 = p_a1.upper(), p_a2.upper()
    ambig = _BASE_COMPLEMENT.get(t1) == t2
    if p1 == t1 and p2 == t2:
        return False, ambig
    if p1 == t2 and p2 == t1:
        return True, ambig
    p1, p2 = _BASE_COMPLEMENT.get(p1), _BASE_COMPLEMENT.get(p2)
    if p1 is None or p2 is None:
        raise ValueError("Alleles do not match")
    if p1 == t1 and p2 == t2:
        return False, ambig
    if p1 == t2 and p2 == t1:
        return True, ambig
    raise ValueError("Alleles do not match")


### Recognize the SNP/A1/A2 projection header
def _isProjectionHeader(header):
    return len(header) >= 3 and tuple(x.upper() for x in header[:3]) == ("SNP", "A1", "A2")


### Detect one metadata-annotated projection file
def projectionAnnotated(pth):
    header, _ = _textHeader(pth)
    return _isProjectionHeader(header)


### Validate annotated supervision against physical sample order
def _validateSupervision(pth, rows, skip, N):
    if rows is None:
        raise ValueError("Annotated supervision requires genotype sample metadata")
    ref = iter(rows)
    count = 0
    missing = object()
    with open(pth, "r", buffering=1024 * 1024) as src:
        for _ in range(skip):
            next(src, None)
        for i, line in enumerate(src, start=skip + 1):
            fields = line.split()
            if not fields:
                continue
            row = next(ref, missing)
            if len(fields) != 3:
                raise ValueError(f"Invalid annotated supervision row {i}")
            if row is missing or (fields[0], fields[1]) != row:
                raise ValueError("FID/IID or sample order differ in supervision file")
            count += 1
    if count != N or next(ref, missing) is not missing:
        raise ValueError("Supervision and genotype samples differ in length")


### Read plain or FID/IID-annotated supervision labels
def readSupervision(pth, N, rows=None):
    header, skip = _textHeader(pth)
    info = len(header) >= 2 and tuple(x.upper() for x in header[:2]) == ("FID", "IID")
    if info:
        if len(header) != 3:
            raise ValueError("Annotated supervision requires FID, IID, and POP columns")
        y = np.loadtxt(pth, dtype=np.int64, usecols=2, skiprows=skip, ndmin=1)
        _validateSupervision(pth, rows, skip, N)
    else:
        y = np.loadtxt(pth, dtype=np.int64, ndmin=1)
    if y.shape != (N,):
        raise ValueError("Supervision file does not match the sample count")
    return y, info


### Validate and orient annotated frequencies against physical marker order
def _alignProjection(pth, P, rows, skip, allow_ambiguous=False):
    if rows is None:
        raise ValueError("Annotated projection requires genotype variant metadata")
    ref = iter(rows)
    missing = object()
    count = 0
    flips = 0
    n_amb = 0
    with open(pth, "r", buffering=1024 * 1024) as src:
        for _ in range(skip):
            next(src, None)
        for i, line in enumerate(src, start=skip + 1):
            fields = line.split()
            if not fields:
                continue
            row = next(ref, missing)
            if len(fields) != P.shape[1] + 3:
                raise ValueError(f"Invalid annotated projection row {i}")
            if row is missing or fields[0] != row[0]:
                raise ValueError("SNP identifiers or variant order differ in projection file")
            try:
                flip, ambig = _alleleFlip(row[1], row[2], fields[1], fields[2])
            except ValueError as err:
                raise ValueError(f"Projection alleles differ at {row[0]}") from err

            # Complementary allele pairs cannot identify strand orientation
            if ambig:
                if not allow_ambiguous:
                    raise ValueError(
                        f"Strand-ambiguous projection variant {row[0]}. "
                        "remove it or use --allow-ambiguous"
                    )
                n_amb += 1
            if flip:
                P[count] = 1.0 - P[count]
                flips += 1
            count += 1
    if count != P.shape[0] or next(ref, missing) is not missing:
        raise ValueError("Projection and genotype variants differ in length")
    return flips, n_amb


### Read plain or SNP/A1/A2-annotated ancestral frequencies
def readProjection(pth, M, K, rows=None, allow_ambiguous=False):
    header, skip = _textHeader(pth)
    info = _isProjectionHeader(header)
    if allow_ambiguous and not info:
        raise ValueError("--allow-ambiguous requires an annotated projection file")
    if info:
        if len(header) != K + 3 or len(set(header[3:])) != K:
            raise ValueError(f"Annotated projection requires SNP, A1, A2, and {K} populations")
        pops = tuple(header[3:])
        P = np.loadtxt(pth, dtype=float, usecols=range(3, K + 3), skiprows=skip, ndmin=2)
    else:
        pops = None
        P = np.loadtxt(pth, dtype=float, ndmin=2)
    if P.shape != (M, K):
        raise ValueError(f"Projection P matrix must have shape ({M:,}, {K:,})")
    lo, hi = float(np.min(P)), float(np.max(P))
    if not (0.0 <= lo and hi <= 1.0):
        raise ValueError("Projection frequencies must lie between zero and one")
    if info:
        flips, n_amb = _alignProjection(pth, P, rows, skip, allow_ambiguous)
    else:
        flips, n_amb = None, None
    return np.ascontiguousarray(P), flips, n_amb, pops


### Validate and bound pooled frequencies for initialization
def prepareFrequencies(f, strict):
    # Strict fits reject empty or edge markers while masked CV uses safe bounds
    miss = (f == -1.0) | ~np.isfinite(f)
    bad = np.any(miss)
    if strict and bad:
        raise ValueError("Cannot initialize from markers with no observations")
    if bad:
        f[miss] = 0.5
    if strict and (np.min(f) <= 0.0 or np.max(f) >= 1.0):
        raise ValueError("Please perform MAF filtering before running fastmixture2")
    if not strict:
        np.clip(f, 1e-5, 1.0 - 1e-5, out=f)


### Initialize P/Q with randomized SVD and ALS
def initializeUnsupervised(G, K, rng, strict=True, marker_count=None, power_iterations=None):
    from fastmixture2 import kernels

    M, N = genotypeShape(G)
    _validateDimensions(M, N)
    f = np.empty(M, dtype=np.float32)
    kernels.estimateFreq(G, f, empty=-1.0)
    _saveFrequencyCache(G, f)
    prepareFrequencies(f, strict)

    B = defaults.initializationMarkerCount(M) if marker_count is None else min(M, int(marker_count))
    if B <= 0:
        raise ValueError("Initialization marker count must be positive")
    power = defaults.SVD_POWER_ITERATIONS if power_iterations is None else int(power_iterations)
    if power < 0:
        raise ValueError("SVD power iterations must be non-negative")
    s = initializationMarkers(M, B) if B < M else None
    c = defaults.svdMarkerChunk(N)
    U, S, V = randomSVD(G, f, K - 1, B, c, power, rng, s)
    if B < M:
        P, Q = factorSubStream(
            G, U, S, V, f, s, c, defaults.ALS_MAX_ITERATIONS, defaults.ALS_TOLERANCE, rng
        )
    else:
        P, Q = factorALS(
            U, S, V, f, defaults.ALS_MAX_ITERATIONS, defaults.ALS_TOLERANCE, rng, gl=isLikelihood(G)
        )
    return P, Q


### Select one deterministic midpoint marker per genome-wide stratum
def initializationMarkers(M, B):
    _validateDimensions(M, 1)
    if B >= M:
        return np.arange(M, dtype=np.uint32)
    x = np.arange(B, dtype=np.uint64)
    return (((2 * x + 1) * M) // (2 * B)).astype(np.uint32)


### Decode and center one SVD marker tile
def _centeredChunk(G, X, f, m, s=None):
    fold, folds, seed = (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)
    if isLikelihood(G):
        if s is None:
            svd.likelihoodChunk(G["data"], X, f, m, fold, folds, seed)
        else:
            svd.likelihoodChunkIndexed(G["data"], X, s, f, m, fold, folds, seed)
        return
    if s is not None:
        if isPacked(G):
            svd.plinkChunkPackedIndexed(G["data"], X, s, f, G["samples"], m, fold, folds, seed)
        else:
            svd.plinkChunkIndexed(G, X, s, f, m)
        return
    if isPacked(G):
        svd.plinkChunkPacked(G["data"], X, f, G["samples"], m, fold, folds, seed)
    else:
        svd.plinkChunk(G, X, f, m)


### Atomically replace one text output after a successful write
def _atomicText(pth, write, *args, **kwargs):
    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    os.makedirs(dr, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(pth)}.", suffix=".tmp", dir=dr)
    try:
        with os.fdopen(fd, "w", buffering=8 * 1024 * 1024) as out:
            write(out, *args, **kwargs)
        os.replace(tmp, pth)
        tmp = None
    finally:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)


### Write one matrix with streamed row identifiers
def _saveInfo(pth, X, rows, head, pops, chunk):
    meta = iter(rows)
    pops = tuple(f"POP{k + 1}" for k in range(X.shape[1])) if pops is None else tuple(pops)
    if len(pops) != X.shape[1] or len(set(pops)) != len(pops):
        raise ValueError("Output population names do not match the matrix columns")
    _atomicText(pth, _writeInfo, X, meta, head, pops, chunk)


### Stream matrix rows and their identifiers to an open output
def _writeInfo(out, X, rows, head, pops, chunk):
    miss = object()
    fmt = "\t".join([defaults.OUTPUT_FORMAT] * X.shape[1]) + "\n"
    out.write("\t".join((*head, *pops)) + "\n")
    for b in range(0, X.shape[0], chunk):
        e = min(b + chunk, X.shape[0])
        buf = []
        for x in X[b:e]:
            row = next(rows, miss)
            if row is miss or len(row) != len(head):
                raise ValueError("Output metadata do not match the matrix rows")
            buf.append("\t".join(row) + "\t" + fmt % tuple(x))
        out.writelines(buf)
    if next(rows, miss) is not miss:
        raise ValueError("Output metadata do not match the matrix rows")


### Stream a plain matrix in bounded row chunks
def _writeMatrix(out, X, chunk):
    for b in range(0, X.shape[0], chunk):
        np.savetxt(out, X[b : b + chunk], fmt=defaults.OUTPUT_FORMAT)


### Write Q with optional FID/IID columns
def saveQ(pth, Q, rows=None, pops=None, chunk=65_536):
    if rows is None:
        _atomicText(pth, np.savetxt, Q, fmt=defaults.OUTPUT_FORMAT)
    else:
        _saveInfo(pth, Q, rows, ("FID", "IID"), pops, chunk)


### Write P in bounded marker chunks with optional SNP/allele columns
def saveP(pth, P, rows=None, pops=None, chunk=65_536):
    if rows is not None:
        _saveInfo(pth, P, rows, ("SNP", "A1", "A2"), pops, chunk)
        return
    _atomicText(pth, _writeMatrix, P, chunk)


### Compute a thin SVD through its smaller Gram matrix
def eigSVD(C, K=None):
    D, V = np.linalg.eigh(np.dot(C.T, C))
    s = slice(None, None, -1) if K is None else slice(None, -(K + 1), -1)
    S = np.sqrt(np.maximum(D[s], 0.0))
    tole = np.finfo(S.dtype).eps * max(C.shape) * S[0]
    if S[-1] <= tole:

        # Fall back when the Gram route cannot recover numerical rank
        U, S, V = np.linalg.svd(C, full_matrices=False)
        n = S.shape[0] if K is None else K
        if K is not None and S[n - 1] <= np.finfo(S.dtype).eps * max(C.shape) * S[0]:
            raise ValueError("Initialization matrix is rank deficient for the selected K")
        return (
            np.ascontiguousarray(U[:, :n]),
            np.ascontiguousarray(S[:n]),
            np.ascontiguousarray(V[:n].T),
        )
    V = V[:, s]
    U = np.dot(C, V * (1.0 / S))
    return (np.ascontiguousarray(U), np.ascontiguousarray(S), np.ascontiguousarray(V))


### Compute a bounded randomized SVD of centered genotypes
def randomSVD(G, f, K, M, chunk, power, rng, s=None):
    N = genotypeShape(G)[1]
    W = (M + chunk - 1) // chunk
    a = 0.0
    L = defaults.svdWidth(M, N, K)
    H = np.zeros((N, L), dtype=np.float32)
    Ht = np.empty_like(H)
    X = np.empty((min(chunk, M), N), dtype=np.float32)
    A = rng.standard_normal(size=(M, L), dtype=np.float32)

    # Prime the randomized range finder
    for w in range(W):
        m = w * chunk
        n = min(chunk, M - m)
        Xw = X[:n]
        Aw = A[m : m + n]
        _centeredChunk(G, Xw, f, m, s)
        np.dot(Xw.T, Aw, out=Ht)
        H += Ht
    Q, _, _ = eigSVD(H)
    H.fill(0.0)

    # Refine the sample-space basis with dynamic shifts
    for _ in range(power):
        for w in range(W):
            m = w * chunk
            n = min(chunk, M - m)
            Xw = X[:n]
            Aw = A[m : m + n]
            _centeredChunk(G, Xw, f, m, s)
            np.dot(Xw, Q, out=Aw)
            np.dot(Xw.T, Aw, out=Ht)
            H += Ht
        if a:
            np.multiply(Q, a, out=Ht)
            H -= Ht
        Q, S, _ = eigSVD(H)
        H.fill(0.0)
        if S[-1] > a:
            a = 0.5 * (S[-1] + a)

    # Extract the requested singular vectors
    for w in range(W):
        m = w * chunk
        n = min(chunk, M - m)
        Xw = X[:n]
        Aw = A[m : m + n]
        _centeredChunk(G, Xw, f, m, s)
        np.dot(Xw, Q, out=Aw)
    U, S, V = eigSVD(A, K)
    V = np.ascontiguousarray(np.dot(Q, V))
    return U, S, V


### Construct augmented ALS marker and sample factors
def _alsFactors(U, S, V, f):
    K = U.shape[1]
    X = np.empty((U.shape[0], K + 1), dtype=U.dtype)
    np.multiply(U, 0.5 * S, out=X[:, :K])
    X[:, K] = f
    W = np.empty((V.shape[0], V.shape[1] + 1), dtype=V.dtype)
    W[:, :-1] = V
    W[:, -1] = 1.0
    return X, W


### Promote an ALS tile before multiplication
def _alsBlock(X, b, e):
    if callable(X):
        return np.asarray(X(b, e), dtype=np.float64)
    if isinstance(X, tuple):
        U, S, f = X
        out = np.empty((e - b, U.shape[1] + 1), dtype=np.float64)
        np.multiply(U[b:e], S, out=out[:, :-1], dtype=np.float64)
        out[:, -1] = f[b:e]
        return out
    return np.asarray(X[b:e], dtype=np.float64)


### Solve the Gram system or request QR for poor conditioning
def _alsNormal(gram, rhs):
    s = np.linalg.eigvalsh(gram)
    if s[-1] <= 0.0 or s[0] <= s[-1] / defaults.ALS_GRAM_CONDITION_LIMIT:
        return None
    try:
        C = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return None
    return C if np.all(np.isfinite(C)) else None


### Reduce least squares by QR without squaring the condition number
def _alsQR(A, B, chunk):
    R = Y = None
    for b in range(0, A.shape[0], chunk):
        e = min(b + chunk, A.shape[0])
        a, y = _alsBlock(A, b, e), _alsBlock(B, b, e)
        if R is not None:
            a, y = np.vstack((R, a)), np.vstack((Y, y))
        q, R = np.linalg.qr(a, mode="reduced")
        Y = q.T @ y
    return np.linalg.lstsq(R, Y, rcond=defaults.ALS_RCOND)[0]


### Fit ALS coefficients with float64 contractions
def _alsRegression(A, B, chunk=defaults.ALS_BLOCK_ROWS):
    AA = np.zeros((A.shape[1], A.shape[1]), dtype=np.float64)
    AB = None
    for b in range(0, A.shape[0], chunk):
        e = min(b + chunk, A.shape[0])
        a, x = _alsBlock(A, b, e), _alsBlock(B, b, e)
        if AB is None:
            AB = np.zeros((a.shape[1], x.shape[1]), dtype=np.float64)
        AA += a.T @ a
        AB += a.T @ x
    C = _alsNormal(AA, AB)
    return _alsQR(A, B, chunk) if C is None else C


### Apply ALS coefficients into float32 storage
def _alsApply(X, C, rows=None, chunk=defaults.ALS_BLOCK_ROWS):
    if rows is None:
        rows = X[0].shape[0] if isinstance(X, tuple) else X.shape[0]
    out = np.empty((rows, C.shape[1]), dtype=np.float32)
    for b in range(0, rows, chunk):
        e = min(b + chunk, rows)
        out[b:e] = _alsBlock(X, b, e) @ C
    return out


### Update P from the augmented low-rank factors
def _alsP(Q, X, W):
    P = _alsApply(X, _alsRegression(Q, W).T)
    svd.projectP(P)
    return P


### Update Q from the augmented low-rank factors
def _alsQ(P, X, W):
    Q = _alsApply(W, _alsRegression(P, X).T)
    svd.projectQ(Q)
    return Q


### Fuse one full-marker ALS sweep without an augmented genome matrix
def _fullALS(Q, U, S, W, f):
    X = (U, 0.5 * S.astype(np.float64), f)
    P = _alsApply(X, _alsRegression(Q, W).T)
    svd.projectP(P)
    Q = _alsApply(W, _alsRegression(P, X).T)
    svd.projectQ(Q)
    return P, Q


### Convert ALS estimates to constrained float64 arrays
def _finishALS(P, Q, gl=False):
    e = 1e-5
    P = P.astype(float)
    Q = Q.astype(float)
    np.clip(P, e, 1.0 - e, out=P)
    if gl:
        np.maximum(Q, e, out=Q)
        Q -= e
        Q *= (1.0 - Q.shape[1] * e) / np.sum(Q, axis=1, keepdims=True)
        Q += e
        return P, Q
    np.clip(Q, e, 1.0 - e, out=Q)
    Q /= Q.sum(axis=1, keepdims=True)
    return P, Q


### Alternate the two augmented least-squares maps
def _factorALS(X, W, iter, tole, rng):
    # Reuse promoted factors across sweeps without unbounded extra storage.
    if X.size + W.size <= defaults.ALS_CACHE_BYTES // 8:
        try:
            X, W = X.astype(np.float64, copy=False), W.astype(np.float64, copy=False)
        except MemoryError:
            pass
    P = rng.random(size=X.shape, dtype=np.float32)
    np.clip(P, 1e-5, 1.0 - 1e-5, out=P)
    Q = _alsQ(P, X, W)

    for _ in range(iter):
        Q0 = Q
        P = _alsP(Q, X, W)
        Q = _alsQ(P, X, W)

        if svd.rmseQ(Q, Q0) < tole:
            break
    return P, Q


### Factor one randomized SVD into ancestry parameters
def factorALS(U, S, V, f, iter, tole, rng, gl=False):
    X, W = _alsFactors(U, S, V, f)
    P, Q = _factorALS(X, W, iter, tole, rng)
    return _finishALS(P, Q, gl)


### Fit the SVD subset before one order-preserving full ALS sweep
def factorSub(U_sub, U_all, S, V, f, s, iter, tole, rng, gl=False):
    X, W = _alsFactors(U_sub, S, V, f[s])
    P0, Q = _factorALS(X, W, iter, tole, rng)
    del X, P0

    P, Q = _fullALS(Q, U_all, S, W, f)
    return _finishALS(P, Q, gl)


### Stream the full-marker SVD projection into one final ALS sweep
def factorSubStream(G, U, S, V, f, s, chunk, iter, tole, rng):
    gl = isLikelihood(G)
    M, N = genotypeShape(G)
    r = U.shape[1]
    X0, W = _alsFactors(U, S, V, f[s])
    P0, Q = _factorALS(X0, W, iter, tole, rng)
    del X0, P0

    A = _alsRegression(Q, W).T
    Z = np.ascontiguousarray(V * (1.0 / S))
    S64 = 0.5 * S.astype(np.float64)
    X_buf = np.empty((min(chunk, M), N), dtype=np.float32)
    U_buf = np.empty((min(chunk, M), r), dtype=np.float32)

    # Regenerate augmented tiles for the QR fallback
    def projected(b, e):
        X, U1 = X_buf[: e - b], U_buf[: e - b]
        _centeredChunk(G, X, f, b)
        np.dot(X, Z, out=U1)
        lo, hi = np.searchsorted(s, (b, e), side="left")
        U1[s[lo:hi] - b] = U[lo:hi]
        return _alsBlock((U1, S64, f[b:e]), 0, e - b)

    P = np.empty((M, Q.shape[1]), dtype=np.float32)
    PP = np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
    PX = np.zeros((Q.shape[1], r + 1), dtype=np.float64)
    for b in range(0, M, chunk):
        e = min(b + chunk, M)
        X = projected(b, e)
        P[b:e] = X @ A
        svd.projectP(P[b:e])
        p = P[b:e].astype(np.float64)
        PP += p.T @ p
        PX += p.T @ X
    C = _alsNormal(PP, PX)
    if C is None:
        C = _alsQR(P, projected, chunk)
    Q = _alsApply(W, C.T)
    svd.projectQ(Q)
    return _finishALS(P, Q, gl)
