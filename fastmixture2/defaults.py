"""Settings for the single production path."""

__author__ = "Jonas Meisner"


# Genotype storage with a crossover based on decoded bytes
PACKED_THRESHOLD_BYTES = 1 << 30
MEMMAP_THRESHOLD_BYTES = 1 << 30
LIKELIHOOD_PARSE_BLOCK_BYTES = 64 << 20
LIKELIHOOD_CACHE_HEADER_BYTES = 256
LIKELIHOOD_CACHE_VERSION = 5
LIKELIHOOD_FREQUENCY_VERSION = 2

# SVD/ALS initialization
INITIALIZATION_MARKERS = 100_000
SVD_POWER_ITERATIONS = 5
SVD_CHUNK_MARKERS = 4_096
SVD_WORKSPACE_BYTES = 512 << 20
GPU_SVD_WORKSPACE_BYTES = 256 << 20
GPU_SVD_MIN_SAMPLES = 8_192
ALS_BLOCK_ROWS = 8_192
ALS_CACHE_BYTES = 64 << 20
ALS_GRAM_CONDITION_LIMIT = 1e8
ALS_RCOND = 1e-10
ALS_MAX_ITERATIONS = 1_000
ALS_TOLERANCE = 1e-4

# Shared SQP continuation
SQP_APPROXIMATE_ITERATIONS = 8
SQP_EXACT_POLISH_ITERATIONS = 2

# CUDA optimizer continuations
GPU_SQP_APPROXIMATE_ITERATIONS = 32
GPU_LIKELIHOOD_APPROXIMATE_ITERATIONS = 1_000
GPU_LIKELIHOOD_LOW_K_ITERATIONS = 50
GPU_LIKELIHOOD_EXACT_POLISH_ITERATIONS = 10
LIKELIHOOD_TRUST_RADIUS = 0.02
# Three exact halvings precede the monotone scalar-EM fallback
LIKELIHOOD_BACKTRACK_STEPS = 3
LIKELIHOOD_CONVERGENCE_WINDOW = 10
LIKELIHOOD_STREAM_MIN_SAMPLES = 256

# CUDA storage
GPU_TILE_BYTES = 512 << 20
GPU_MIN_TILE_BYTES = 128 << 20
GPU_PREFETCH_MIN_TILES = 3
GPU_MEMORY_RESERVE_BYTES = 512 << 20

# Sample-owned CPU EM reductions for large panels
EM_TILED_MIN_SAMPLES = 16_384

# Shared marker windows and CPU SQP storage
HYBRID_BATCHES = 32
GENOTYPE_WARM_ITERATIONS = 0
HYBRID_WARM_ITERATIONS = 2
HYBRID_MIN_BLOCK_MARKERS = 1_250
FULL_MAP_CROSSOVER = 25_000_000
CPU_SQP_SAMPLE_BLOCK = 512
CPU_SQP_MARKER_BLOCK = 512
SQP_MAX_COMPONENTS = 128
SQP_MARKER_CHUNK = 65_536
SQP_SAMPLE_CHUNK = 4_096
SQP_MARKER_WORKSPACE_BYTES = 512 << 20
SQP_STREAM_WORKSPACE_BYTES = 4 << 30
SQP_STREAM_MIN_SAMPLES = 2_000

# ZAL acceleration
ZAL_DEPTH = 3
ZAL_RIDGE = 1e-10
ZAL_MAX_COEFFICIENT = 100.0

# Progress and output
OPTIMIZER_TOLERANCE = 1e-9
GENOTYPE_PROGRESS_INTERVAL = 1
LIKELIHOOD_PROGRESS_INTERVAL = 5
BOOT_REPLICATES = 200
BOOT_ITERATIONS = 3
BOOT_BLOCK_CM = 10.0
BOOT_PROGRESS = 10
CHECKPOINT_INTERVAL = 25
OUTPUT_FORMAT = "%.10f"


### Select the genome-wide SVD marker count
def initializationMarkerCount(M):
    return min(M, INITIALIZATION_MARKERS)


### Bound one decoded float32 SVD tile
def svdMarkerChunk(N):
    if N <= 0:
        raise ValueError("SVD requires at least one sample")
    return max(1, min(SVD_CHUNK_MARKERS, SVD_WORKSPACE_BYTES // (4 * N)))


### Select a full-rank randomized-SVD search width
def svdWidth(M, N, K):
    return min(M, N - 1, max(K + 10, 20))


### Bound one CPU SQP marker workspace
def sqpMarkerChunk(M, K, chunk=SQP_MARKER_CHUNK, p32=False):
    b = (K * K + K) * (12 if p32 else 8)
    return max(1, min(M, chunk, SQP_MARKER_WORKSPACE_BYTES // b))


### Select the low-K CUDA likelihood handoff
def gpuLikelihoodIterations(K):
    if K <= 3:
        return GPU_LIKELIHOOD_LOW_K_ITERATIONS
    return GPU_LIKELIHOOD_APPROXIMATE_ITERATIONS


### Select the shared SQP continuation ceiling
def sqpApproximateIterations(K, gpu=False):
    if gpu and K > 3:
        return GPU_SQP_APPROXIMATE_ITERATIONS
    return SQP_APPROXIMATE_ITERATIONS


### Select the marker-window count
def hybridBatches(M, batches=HYBRID_BATCHES, minimum=HYBRID_MIN_BLOCK_MARKERS):
    return min(batches, max(1, M // minimum), M)


### Prefer marker windows below the full-map crossover
def useBatchWarm(M, N, fixed=False):
    return fixed or M * N < FULL_MAP_CROSSOVER


### Start called-genotype fits directly with safeguarded SQP/ZAL
def hybridWarmIterations(gl=False):
    return HYBRID_WARM_ITERATIONS if gl else GENOTYPE_WARM_ITERATIONS


### Select an adaptive CUDA tile target within the production bounds
def gpuTileBytes(size, limit=GPU_TILE_BYTES):
    return min(limit, max(GPU_MIN_TILE_BYTES, size // 8))
