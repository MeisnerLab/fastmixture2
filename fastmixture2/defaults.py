"""Runtime and optimizer defaults."""

__author__ = "Jonas Meisner"

from numbers import Integral

# Estimation
K_MAX = 128

# Genotype storage and likelihood caching
MEMMAP_THRESHOLD_BYTES = 1 << 30  # Packed or float32 bytes
INPUT_COPY_BYTES = 64 << 20
LIKELIHOOD_PARSE_BLOCK_BYTES = 64 << 20
PROJECTION_BLOCK_BYTES = 8 << 20
LIKELIHOOD_CACHE_HEADER_BYTES = 256
LIKELIHOOD_CACHE_VERSION = 6
LIKELIHOOD_FREQUENCY_VERSION = 2

# Initialization
BATCH_CACHE_BYTES = 128 << 20
INITIALIZATION_MARKERS = 50_000
INITIALIZATION_SAMPLES = 50_000
SVD_POWER_ITERATIONS = 10
SVD_CHUNK_MARKERS = 4_096
SVD_WORKSPACE_BYTES = 512 << 20
GPU_SVD_WORKSPACE_BYTES = 256 << 20
GPU_SVD_MIN_SAMPLES = 256
ALS_BLOCK_ROWS = 8_192
ALS_CACHE_BYTES = 64 << 20
ALS_GRAM_CONDITION_LIMIT = 1e8
ALS_RCOND = 1e-10
ALS_MAX_ITERATIONS = 1_000
ALS_TOLERANCE = 1e-4

# Refinement
GPU_SQP_EXACT_POLISH_ITERATIONS = 2
LIKELIHOOD_TRUST_RADIUS = 0.02
# Halve the step before falling back to EM
LIKELIHOOD_BACKTRACK_STEPS = 3
LIKELIHOOD_CONVERGENCE_WINDOW = 10

# CUDA storage
GPU_TILE_BYTES = 512 << 20
GPU_SQP_STAT_BYTES = 512 << 20
GPU_SQP_FULL_STAT_BYTES = 36 << 30
GPU_SQP_WORKSPACE_BYTES = 128 << 20
GPU_BOOT_STAT_BYTES = 36 << 30
GPU_MIN_TILE_BYTES = 128 << 20
GPU_PREFETCH_MIN_TILES = 3
GPU_MEMORY_RESERVE_BYTES = 512 << 20

# Sample-owned CPU EM reductions for large panels
EM_TILED_MIN_SAMPLES = 16_384

# CPU SQP storage
SQP_MARKER_CHUNK = 65_536
SQP_SAMPLE_CHUNK = 4_096
SQP_MARKER_WORKSPACE_BYTES = 512 << 20
SQP_PAIR_WORKSPACE_BYTES = 1 << 30
SQP_PAIR_MAX_BYTES = 8 << 30
SQP_SAMPLE_WORKSPACE_BYTES = 4 << 30
SQP_BLAS_WORKSPACE_BYTES = 64 << 20
CPU_READAHEAD_BYTES = 64 << 20

# ZAL acceleration
ZAL_DEPTH = 3
ZAL_RIDGE = 1e-10
ZAL_MAX_COEFFICIENT = 100.0

# Progress and output
OPTIMIZER_TOLERANCE = 1e-10
GENOTYPE_PROGRESS_INTERVAL = 1
LIKELIHOOD_PROGRESS_INTERVAL = 5
BOOT_REPLICATES = 200
BOOT_ITERATIONS = 3
BOOT_BLOCK_CM = 10.0
CHECKPOINT_INTERVAL = 25
CHECKPOINT_SECONDS = 600.0
OUTPUT_FORMAT = "%.10f"


### Validate K
def validateK(K):
    if not isinstance(K, Integral) or isinstance(K, bool) or not 1 <= K <= K_MAX:
        raise ValueError(f"Please select K=1..{K_MAX}")
    return int(K)


### Select the genome-wide SVD marker count
def initializationMarkerCount(M):
    return min(M, INITIALIZATION_MARKERS)


### Bound the float32 SVD tile size
def svdMarkerChunk(N):
    if N <= 0:
        raise ValueError("SVD requires at least one sample")
    return max(1, min(SVD_CHUNK_MARKERS, SVD_WORKSPACE_BYTES // (4 * N)))


### Bound the randomized-SVD search width
def svdWidth(M, N, K):
    return min(M, N - 1, max(K + 10, 20))


### Bound the CPU SQP marker workspace
def sqpMarkerChunk(M, K, chunk=SQP_MARKER_CHUNK):
    b = (K * K + K) * 8
    return max(1, min(M, chunk, SQP_MARKER_WORKSPACE_BYTES // b))


### Bound CPU sample shards
def sqpSampleChunk(N, K, chunk=None, mapped=False):
    if chunk is None:
        chunk = 16_384 if K <= (32 if mapped else 16) else SQP_SAMPLE_CHUNK
    n = max(1, SQP_SAMPLE_WORKSPACE_BYTES // (8 * K * (K + 1)))
    return min(N, chunk, n)


### Adapt the CPU pair-statistics budget to capacity and live headroom
def sqpPairWorkspaceBytes(ram=0, data_bytes=0, work_bytes=0, over_ram=False, avail_ram=None):
    base = SQP_PAIR_WORKSPACE_BYTES
    cap = SQP_PAIR_MAX_BYTES
    if base <= 0:
        return 0
    if ram > 0 and cap > base and base >= (1 << 30):
        share = ram // 4
        avail = (
            share - work_bytes if over_ram else min(share, (3 * ram) // 4 - data_bytes - work_bytes)
        )
        budget = min(cap, max(base, avail))
    else:
        budget = base
    if avail_ram is not None:
        # Leave headroom for peer allocations and keep cached panels resident
        free = avail_ram if over_ram else avail_ram - data_bytes
        live = min(max(0, free) // 2, max(0, free - SQP_MARKER_WORKSPACE_BYTES))
        budget = min(budget, live)
    return max(0, budget)


### Bound the CUDA tile size
def gpuTileBytes(size, limit=GPU_TILE_BYTES):
    return min(limit, max(GPU_MIN_TILE_BYTES, size // 8))
