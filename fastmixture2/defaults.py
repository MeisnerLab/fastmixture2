"""Runtime and optimizer defaults."""

__author__ = "Jonas Meisner"

from numbers import Integral

# Estimation
K_MAX = 128

# Genotype storage and likelihood caching
PACKED_THRESHOLD_BYTES = 1 << 30  # Decoded bytes
MEMMAP_THRESHOLD_BYTES = 1 << 30  # Packed bytes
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

# CUDA float32 and float64 iteration limits
GPU_SQP_APPROXIMATE_ITERATIONS = 32
GPU_SQP_LOW_K_ITERATIONS = 8
GPU_SQP_EXACT_POLISH_ITERATIONS = 2
GPU_SQP_BLAS_MIN_VALUES = 8 << 20
GPU_SQP_Q_REUSE_MIN_K = 10
GPU_SQP_Q_REUSE_DELAY = 8
GPU_SQP_Q_CACHE_BYTES = 64 << 20
GPU_LIKELIHOOD_APPROXIMATE_ITERATIONS = 1_000
GPU_LIKELIHOOD_LOW_K_ITERATIONS = 50
GPU_LIKELIHOOD_EXACT_POLISH_ITERATIONS = 10
LIKELIHOOD_TRUST_RADIUS = 0.02
# Halve the step before falling back to EM
LIKELIHOOD_BACKTRACK_STEPS = 3
LIKELIHOOD_CONVERGENCE_WINDOW = 10

# CUDA storage
GPU_TILE_BYTES = 512 << 20
GPU_MIN_TILE_BYTES = 128 << 20
GPU_PREFETCH_MIN_TILES = 3
GPU_MEMORY_RESERVE_BYTES = 512 << 20

# Sample-owned CPU EM reductions for large panels
EM_TILED_MIN_SAMPLES = 16_384

# Shared marker windows and CPU SQP storage
HYBRID_BATCHES = 32
HYBRID_WARM_ITERATIONS = 2
HYBRID_MIN_BLOCK_MARKERS = 1_250
SQP_MARKER_CHUNK = 65_536
SQP_SAMPLE_CHUNK = 4_096
SQP_MARKER_WORKSPACE_BYTES = 512 << 20
SQP_SAMPLE_WORKSPACE_BYTES = 4 << 30
SQP_BLAS_WORKSPACE_BYTES = 64 << 20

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
CHECKPOINT_INTERVAL = 25
OUTPUT_FORMAT = "%.10f"


### Validate K
def validateK(K):
    if not isinstance(K, Integral) or not 2 <= K <= K_MAX:
        raise ValueError(f"Please select K=2..{K_MAX}")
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


### Select the CUDA float32 likelihood iteration limit
def gpuLikelihoodIterations(K):
    if K <= 3:
        return GPU_LIKELIHOOD_LOW_K_ITERATIONS
    return GPU_LIKELIHOOD_APPROXIMATE_ITERATIONS


### Select the CUDA float32 SQP iteration limit
def gpuSqpIterations(K):
    if K <= 3:
        return GPU_SQP_LOW_K_ITERATIONS
    return GPU_SQP_APPROXIMATE_ITERATIONS


### Select the marker-window count
def hybridBatches(M, batches=HYBRID_BATCHES, minimum=HYBRID_MIN_BLOCK_MARKERS):
    return min(batches, max(1, M // minimum), M)


### Bound the CUDA tile size
def gpuTileBytes(size, limit=GPU_TILE_BYTES):
    return min(limit, max(GPU_MIN_TILE_BYTES, size // 8))
