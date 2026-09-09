# fastmixture2 (v2.0.0)

[![PyPI version](https://img.shields.io/pypi/v/fastmixture2)](https://pypi.org/project/fastmixture2/)
[![Python versions](https://img.shields.io/pypi/pyversions/fastmixture2)](https://pypi.org/project/fastmixture2/)
[![Tests](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml/badge.svg)](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE)

**fastmixture2** estimates individual ancestry proportions and ancestral allele
frequencies from genotype data. It combines a randomized SVD/ALS initialization
with safeguarded maximum-likelihood optimization of the standard admixture
model.

Developed under **MeisnerLab**, fastmixture2 is a separate package and repository
from the original [fastmixture v1.3.0](https://github.com/Rosemeis/fastmixture).
It installs as `fastmixture2` and provides the `fastmixture2` command.

fastmixture2 v2.0.0 keeps the original compact PLINK workflow, randomized SVD/ALS
foundation, and fast quasi-Newton warm updates. It adds genotype-likelihood
inference, packed-genotype kernels, a CuPy/CUDA implementation, mixed-precision
continuation, adaptive asynchronous streaming with a spare-VRAM tile cache, and
full-data likelihood safeguards.

## Installation

fastmixture2 requires Python 3.10 or later.

Install from source until the first fastmixture2 release is published to PyPI:

```bash
git clone https://github.com/MeisnerLab/fastmixture2.git
cd fastmixture2
python -m pip install .

# Optional NVIDIA GPU support for CUDA 13
python -m pip install '.[gpu-cuda13]'
```

After a PyPI release is available, install it with:

```bash
python -m pip install fastmixture2
python -m pip install 'fastmixture2[gpu-cuda13]'  # Optional NVIDIA GPU support
```

The CPU extensions are compiled during installation. Source installations need
a C compiler with OpenMP support. GPU runs additionally require an NVIDIA CUDA
driver compatible with the installed CuPy package.

The supplied Conda environments reproduce the CPU and NVIDIA GPU source
installations:

```bash
conda env create -f environment-cpu.yml
# or
conda env create -f environment-gpu.yml
```

## Input data

### Called genotypes

The input is a PLINK 1 binary dataset represented by matching `.bed`, `.bim`,
and `.fam` files. Supply their shared prefix:

```bash
fastmixture2 -b cohort -k 5
```

The BED file must be SNP-major. Missing genotypes are supported, but standard
sample and variant QC should be completed before ancestry estimation.
`--genotype-storage auto` keeps small CPU inputs decoded when that is faster
and switches large inputs to direct PLINK two-bit kernels. Use
`--genotype-storage packed` to force the lower-memory path. CUDA always uses
packed input.

### Genotype likelihoods

Low-coverage data can be supplied as a gzipped ANGSD Beagle file. Its three
likelihood columns per sample are normalized internally, so either likelihoods
or proportional likelihoods are accepted. Exactly uniform triplets are treated
as uninformative observations throughout initialization and optimization.

```bash
fastmixture2 --beagle cohort.beagle.gz -k 5 -o cohort
```

By default, fastmixture2 parses the likelihoods into memory and does not write a
cache. To save and reuse the standard `OUTPUT.gl.npy` cache, request it
explicitly:

```bash
fastmixture2 --beagle cohort.beagle.gz --save-gl-cache -k 5 -o cohort
```

Alternatively, choose an explicit reusable cache path across runs or values of
`K` with:

```bash
fastmixture2 --beagle cohort.beagle.gz --gl-cache cohort.gl.npy -k 5
```

An optional cache needs approximately `8 × variants × samples` bytes. Its
metadata ties it to both the source and exact cache-file generation, and
normalized likelihood values are checked while each cache is built. Reuse
authenticates that validated generation without rescanning its full payload. A
changed, incomplete, or structurally invalid cache is rebuilt atomically. New
caches are written in one streaming pass with a bounded parse buffer, while a
small `.json` sidecar and `.lock` file protect metadata and concurrent local
runs. CPU unsupervised initialization also saves pooled marker frequencies in
`CACHE.freq.npy` (approximately four bytes per marker) for reuse across K and
seed runs. These frequencies are bound to the validated cache generation;
missing or invalid frequency sidecars are recomputed without rebuilding valid
likelihood data. Exact CV always estimates frequencies from its training fold.
Without a persistent cache, Beagle input is still decompressed only once
through automatically removed temporary binary storage; panels below the 1 GiB
memory-map threshold are then retained in RAM. Genotype-likelihood input
supports unsupervised, supervised, projection, and cross-validation analyses on
CPU and NVIDIA GPU. Bootstrap refits use the CPU kernels after either CPU or GPU
point estimation. Likelihood QC and marker filtering should be done in ANGSD or
another upstream workflow.

## Usage

Run an unsupervised CPU analysis with:

```bash
fastmixture2 -b cohort -k 5 -o cohort
```

Use the NVIDIA GPU implementation with:

```bash
fastmixture2 -b cohort -k 5 --gpu -o cohort.gpu
```

The same option accelerates genotype-likelihood estimation:

```bash
fastmixture2 --beagle cohort.beagle.gz -k 5 --gpu -o cohort.gl.gpu
```

The GPU path supports unsupervised, supervised, projection, and CV analyses for
both called genotypes and genotype likelihoods, with `2 <= K <= 16`. It
automatically chooses resident or streamed computation from the available
device memory. Unsupervised CPU and GPU runs share the deterministic
100,000-marker subset, seed, and five-power SVD/ALS settings for every K.
Large-sample GPU runs evaluate that profile with tiled CUDA, so floating-point
results need not be bit-identical. The CPU path remains the default.

Common controls are `--threads`, `--seed`, `--iter`, and `--tole`. Their
defaults and all advanced options are shown by `fastmixture2 --help`. Production
algorithm settings are intentionally not exposed as tuning flags.

### Supervised estimation

Fix the ancestry of reference individuals while estimating `P` and the
remaining ancestry proportions with:

```bash
fastmixture2 -b cohort -k 5 --supervised populations.txt -o cohort.supervised
```

Use `--beagle cohort.beagle.gz` instead of `-b cohort` to estimate the same
model directly from genotype likelihoods. Add `--gpu` with either input format
to keep the constrained Q and P updates on CUDA.

The supervision file may contain one integer per sample in physical input
order. Values `1` through `K` identify reference populations and `0` leaves a
sample unassigned. For a checked analysis, add a header and the input sample
identifiers:

```text
FID IID POP
family1 sample1 1
family2 sample2 0
```

fastmixture2 auto-detects this format and requires every FID/IID pair and its
order to match the PLINK FAM or Beagle header. The plain one-column format
remains supported, but its sample order cannot be verified. At least one sample
must have a nonzero reference label. Supervised CPU likelihood runs support up
to 255 components, while CUDA supports `2 <= K <= 16`.

### Projection

Project new individuals onto fixed ancestral allele frequencies with:

```bash
fastmixture2 -b new_samples -k 5 --projection reference.P -o new_samples.projected
```

Projection accepts the same fixed P matrix with Beagle input and optimizes Q
without allocating P proposal matrices. Add `--gpu` with either input format
to use the resident or streamed Q-only CUDA optimizer.

Projection optimizes only the ancestry proportions. It does not update the
frequency matrix.

An annotated reference P matrix is checked against the target marker order and
alleles before optimization:

```text
SNP A1 A2 POP1 POP2 POP3 POP4 POP5
rs1 A G 0.02 0.08 0.15 0.04 0.10
```

Direct, swapped, strand-complemented, and complement-swapped allele pairs are
recognized. Swapped orientations are transformed as `P = 1 - P`. Marker IDs
and physical order must match exactly.

A/T and C/G variants are strand-ambiguous: their allele labels cannot determine
whether two panels use the same strand or opposite strands. Annotated projection
therefore rejects them by default. Prefer removing these variants while
harmonizing the reference and target panels. If both panels are already known
to use the same strand convention, `--allow-ambiguous` trusts their listed
allele order, counts the accepted ambiguous variants, and records that assumption
in the console and log. This check shares the existing streaming metadata pass
and does not allocate a marker-sized alignment copy.

A plain numeric P matrix remains valid, but fastmixture2 must then assume that
its variants, order, strands, and counted alleles match.

### Cross-validation

Cross-validation is available for unsupervised estimation. Estimate predictive
error with genotype masking:

```bash
fastmixture2 -b cohort -k 5 --cv 5 -o cohort.cv
```

With Beagle input, each fold withholds complete likelihood triplets and reports
mean held-out negative log marginal likelihood instead of called-genotype
prediction error (one-half binomial deviance):

```bash
fastmixture2 --beagle cohort.beagle.gz -k 5 --cv 5 -o cohort.gl.cv
```

Compare several values of `K` using the same seed and fold count. The preferred
model generally has the lowest cross-validation error. By default, every fold
warm-starts an isolated P/Q copy from the completed full-data estimate, refits
only its unmasked training entries, and scores every held-out entry under the
selected data objective. This is the scalable biobank setting, but it is an
approximate model-selection diagnostic because held-out entries influenced the
initializer in a non-convex problem. Add `--gpu` to accelerate the isolated fold
refits. Use `--cv-tole` only when a different masked-fold optimizer tolerance is
required.

For a leakage-free confirmation, `--exact-cv` computes an independent SVD/ALS
initialization from each fold's masked training entries:

```bash
fastmixture2 -b cohort -k 5 --cv 5 --exact-cv --gpu -o cohort.exact-cv
```

Exact CV is substantially slower because it repeats SVD/ALS for every fold.
Its fold-specific SVD/ALS stays on the mask-aware CPU path. `--gpu` accelerates
the subsequent fold refits.
Use default CV to scan K at biobank scale, then confirm the leading model or
models with `--exact-cv` when strict validation isolation is required.

### Bootstrap uncertainty

Estimate local warm-refit moving-block standard errors for Q with:

```bash
fastmixture2 -b cohort -k 5 --bootstrap -o cohort
```

`--bootstrap` uses 200 replicates by default, or accepts an explicit count such
as `--bootstrap 1000`. Each replicate resamples fixed-width runs of consecutive
SNPs, starts from the completed full-data P/Q estimate, and applies three
accelerated warm refit iterations. Fully converging hundreds of biobank-scale
replicates would usually dominate the primary analysis. The warm refits keep
the cost bounded and usually preserve the full-fit component labeling. These
are local rather than fully reoptimized bootstrap estimates. Replicate Q
matrices are summarized online, so memory use does not grow with the number of
replicates.

For PLINK input, blocks are sampled independently within each physical BIM
chromosome, and every chromosome contributes its original marker count. Blocks
therefore never cross chromosome boundaries. The default block length is
chosen to span 10 cM on average from chromosomes with usable BIM genetic-map
spans. If those positions are absent or zero, specify the length in markers,
for example `--bootstrap-block 1500`. Beagle files do not contain chromosome
or genetic-map metadata, so `--bootstrap-block` is required and its ordered
marker stream is treated as one segment:

```bash
fastmixture2 --beagle cohort.beagle.gz -k 5 --bootstrap 200 --bootstrap-block 1500
```

The primary fit still uses CUDA when `--gpu` is selected. Bootstrap refits use
fused multiplicity-weighted CPU kernels that scan each distinct resampled SNP
once. One uint32 marker-weight workspace is reused across every replicate. In
projection mode, the resulting errors are conditional on the supplied
fixed P. Supervised reference rows remain fixed and therefore have zero Q
uncertainty. Bootstrap uncertainty and cross-validation are separate analyses
and cannot be requested together.

### Checkpointing

Long CPU or GPU runs can be resumed from a checkpoint:

```bash
fastmixture2 -b cohort -k 5 --checkpoint run.ckpt -o cohort
fastmixture2 -b cohort -k 5 --resume run.ckpt -o cohort
```

Checkpoints are atomically written and bound to the input and any supervision
or projection file, preventing accidental resumption on a different analysis.
Joint fits store P/Q, while projection checkpoints store only Q and reattach
the immutable, source-bound P matrix. On resume, fastmixture2 recomputes the
exact data likelihood instead of trusting checkpoint objective metadata.

Use `fastmixture2 --help` for all runtime and convergence options.

## Output

For `-o cohort -k 5 -s 42`, fastmixture2 writes:

| File | Contents |
|---|---|
| `cohort.K5.s42.Q` | Sample ancestry proportions, with one row per sample |
| `cohort.K5.s42.P` | Ancestral allele frequencies, with one row per variant |
| `cohort.K5.s42.Q_se` | Bootstrap standard errors for Q when requested |
| `cohort.K5.s42.log` | Settings, convergence, likelihood, and optional CV/bootstrap summaries |

Outputs are plain numeric matrices by default. Add `--write-info` to write a
header plus `FID IID` before Q and `SNP A1 A2` before P. Population columns are
named `POP1` through `POPK`, so the two files share the same component labels:

```bash
fastmixture2 -b cohort -k 5 --write-info -o cohort
```

Projection does not rewrite the supplied fixed P matrix. In joint estimation,
`--no-freqs` suppresses P output when only Q is needed. Publication is grouped
atomically, and optional P or Q-standard-error files left by an older run with
the same output stem are removed from the new generation.

For PLINK input, P's `A1` is the BIM A1 allele counted by the model. ANGSD
Beagle likelihoods encode allele1/allele1, allele1/allele2, and allele2/allele2,
so P's `A1` is Beagle allele2. Beagle has one sample label rather than separate
family and individual fields. That label is written to both FID and IID.

The console keeps a compact progress view. Called-genotype fits report each
optimizer iteration. Genotype-likelihood fits report every fifth iteration.
Warm-up epochs are timed separately and are not included in optimizer iteration
numbering. Each displayed time covers only the interval since the previous
report. Counts, iteration numbers, likelihoods, and memory sizes use grouped
digits consistently in the console and log. Command options and paths remain
literal. Storage, precision, backend, warm-state, and other runtime details are
retained in the log file.

Ancestry components are not intrinsically ordered. Runs with different seeds
may therefore require component matching before comparing `P` or `Q`. For final
analyses, use multiple seeds and retain the converged run with the highest
log-likelihood.

## Method

For genotype count `g_ij` of individual `i` at variant `j`, fastmixture2 uses

```text
g_ij ~ Binomial(2, q_i p_j^T),
```

where rows of `Q` are ancestry proportions on the simplex and entries of `P`
are ancestral allele frequencies in `[0, 1]`. The randomized SVD stage and
augmented low-rank ALS maps give a fast likelihood-free starting point. The
final SQP/ZAL stage optimizes the binomial log-likelihood and accepts
accelerated proposals only after a full-data float64 likelihood check. If local
quadratic curvature stalls, one exact EM/QN proposal is scored before stopping.

Large CPU Q updates tile marker and sample loops to keep active statistics in
cache while retaining the existing bounded sample shards. At 16,384 or more
samples, CPU EM maps assign each worker its own sample rows and combine small
marker statistics. This removes the full Q reduction buffer per worker in warm
updates, fallback maps, projection and bootstrap, for all three input layouts.
The reduction order can change the last bits of a result. Precision schedules,
convergence tolerances and full-data likelihood checks stay the same. These
changes have been tested on synthetic panels with up to 500,000 samples.
Whole-biobank runtime and performance on files larger than RAM still need
measurement.

Fresh called-genotype CPU and resident CUDA fits share the optional two-epoch
marker-window QN warm phase below the full-map crossover. Eligible packed CPU
and resident CUDA fits then use a common eight-iteration approximate-statistic
phase before two or more exact float64 SQP/ZAL iterations. High-K CUDA fits may
extend the approximate continuation to 32 iterations. Streamed and resumed
CUDA fits remain float64 throughout. Every warm phase and SQP/ZAL proposal is
accepted only after a full-data likelihood check, with the preceding checkpoint
restored on rejection.

For genotype likelihoods `l_ij(g)`, fastmixture2 instead maximizes

```text
sum_ij log sum_g l_ij(g) Pr(g | q_i p_j^T).
```

Posterior dosages connect this objective to the existing SVD/ALS and EM/QN
framework. Eligible CPU runs retain the marker-window EM/QN warm phase and use
bounded observed-information trust steps through `K = 128`. Larger K remains
on scalar EM/QN. Fresh resident CUDA runs use float32 EM/QN statistics before a
float64 trust-region tail. Every K uses a ten-step progress test. The mixed
ceiling is 50 iterations for `K <= 3` and 1,000 otherwise. Parameters,
curvature solves, and every accepted-state likelihood remain float64. Every
trust step is backtracked against the full-data marginal likelihood and falls
back to scalar QN when necessary. Streamed CUDA remains on float64 EM/QN without
the resident trust tail. Memory-mapped multi-tile streams can overlap host
reads, device transfers, and kernels and retain a prefix of complete tiles when
VRAM permits.

## Development and tests

The code uses four-space indentation, a 100-character line limit and Ruff for
formatting and import order. Helpers use camelCase names and short `###`
comments. Tests use `unittest.TestCase`, `subTest` for repeated cases and NumPy
assertions for numerical comparisons.

Build a portable wheel and test the installed package with:

```bash
python -m pip install --upgrade build cython ruff twine
ruff format --check .
ruff check .
FASTMIXTURE2_PORTABLE=1 python -m build
python tests/validate_distribution.py dist/*
python -m twine check dist/*
python -m pip install --force-reinstall dist/*.whl
python tests/run_tests.py --threads 1
python tests/run_tests.py --threads 2
```

The runner configures native threads before importing numerical libraries and
runs from a temporary directory so the source checkout cannot shadow the
installed wheel. CUDA tests skip when no usable device is available. With the
GPU dependencies installed, use `python tests/run_tests.py --require-cuda` to
require a working CUDA device.

CPU CI runs on Linux and macOS with Python 3.10, 3.12 and 3.14. The manual CUDA
workflow requires a self-hosted Linux runner with the `x64` and `gpu` labels and
a CUDA 13-compatible NVIDIA driver. It fails if CUDA is unavailable.

Source code, tests and GitHub workflows belong in the repository. Benchmarks,
local reports, data, environments and generated outputs are ignored. The source
distribution includes the tests and their helpers. The wheel contains only the
runtime package and its metadata.

## Citation

If you use fastmixture2, please cite:

> Santander CG, Refoyo Martinez A, and Meisner J. *Faster model-based estimation
> of ancestry proportions*. Peer Community Journal, 4:e115, 2024.
> [doi:10.24072/pcjournal.503](https://doi.org/10.24072/pcjournal.503)

fastmixture2 v2.0.0 retains the statistical model and SVD/ALS foundation described in
the paper, but substantially changes the optimizer and computing system. Please
report the software version, `K`, seed, execution device, and principal command
options needed to reproduce an analysis.

## License

fastmixture2 is licensed under the
[GNU General Public License v3.0](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE).

## Authors

- Cindy G. Santander
- Alba Refoyo-Martinez
- Jonas Meisner
