# fastmixture2 (v2.0.0)

[![PyPI version](https://img.shields.io/pypi/v/fastmixture2)](https://pypi.org/project/fastmixture2/)
[![Python versions](https://img.shields.io/pypi/pyversions/fastmixture2)](https://pypi.org/project/fastmixture2/)
[![Tests](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml/badge.svg)](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE)

**fastmixture2** estimates individual ancestry proportions and ancestral allele
frequencies under the standard admixture model. It combines randomized SVD/ALS
initialization with maximum-likelihood fitting and supports PLINK genotypes and
ANGSD Beagle likelihoods on CPU and NVIDIA GPU.

Developed under **MeisnerLab**, fastmixture2 is a separate package and repository
from the original [fastmixture v1.3.0](https://github.com/Rosemeis/fastmixture).

The called-genotype optimizer follows the established SQP/ZAL approach used by
[ADMIXTURE](https://dalexander.github.io/admixture/) and current ADAMIXTURE BR-QN.
Its implementation combines packed and streamed kernels, compact acceleration
history, and exact-likelihood safeguards.

## Installation

Requires **Python 3.10+**. Until the first PyPI release, install from source:

```bash
git clone https://github.com/MeisnerLab/fastmixture2.git
cd fastmixture2
python -m pip install .

# Optional NVIDIA GPU support for CUDA 13
python -m pip install '.[gpu-cuda13]'
```

After a PyPI release is available:

```bash
python -m pip install fastmixture2
python -m pip install 'fastmixture2[gpu-cuda13]'  # Optional NVIDIA GPU support
```

Source installation compiles the CPU extensions and requires a C compiler with
OpenMP support. GPU runs also require a compatible NVIDIA CUDA driver.
CPU parallelism uses OpenMP and BLAS via `--threads`. It does not require a
free-threaded Python build. Free-threaded Python is not yet validated.

Alternatively, use the supplied Conda environments:

```bash
conda env create --file environment-cpu.yml
# or
conda env create --file environment-gpu.yml
```

## Input data

### Called genotypes

Supply the shared prefix of matching PLINK 1 `.bed`, `.bim` and `.fam` files
with `--bfile cohort`.

The BED file must be SNP-major. Missing genotypes are supported. Apply sample
and variant QC before estimation. The default `--genotype-storage auto` uses
decoded storage for small CPU inputs and packed two-bit storage for large ones.
Use `--genotype-storage packed` to force packed storage. CUDA always uses it.

### Genotype likelihoods

Supply a gzipped ANGSD Beagle file with `--beagle cohort.beagle.gz`. The three
likelihoods per sample are normalized internally, so proportional likelihoods
are accepted. All three normalized values are stored as float32, including
small and zero likelihoods. Exactly uniform triplets carry no ancestry information
and are excluded from stopping-criterion counts, including in CV training folds.
EM normalization remains separate. Apply likelihood QC and marker filtering upstream.

Caching is optional. Save `OUTPUT.gl.npy` or choose a cache to reuse across K
and seed runs:

```bash
fastmixture2 --beagle cohort.beagle.gz --K 5 --save-gl-cache --out cohort
fastmixture2 --beagle cohort.beagle.gz --K 5 --gl-cache cohort.gl.npy
```

A cache needs approximately `12 × variants × samples` bytes. It is validated
against its source and rebuilt if the source changes or the cache is invalid.
Older two-value caches are rebuilt automatically (cache format version 5).
CPU unsupervised runs also reuse pooled frequencies in `CACHE.freq.npy`, adding
about four bytes per marker. Exact CV always estimates training-fold frequencies.
Without a persistent cache, Beagle input is decompressed once through temporary
storage that is removed automatically.

## Usage

Run an unsupervised CPU analysis with eight threads:

```bash
# PLINK genotypes
fastmixture2 --bfile cohort --K 5 --threads 8 --out cohort

# ANGSD Beagle likelihoods
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 --out cohort.gl
```

Add `--gpu` with either input format to use NVIDIA CUDA:

```bash
fastmixture2 --bfile cohort --K 5 --gpu --out cohort.gpu
```

GPU estimation supports all fitting modes and CV for both input formats, with
`2 <= K <= 16`. It chooses resident or streamed computation from available
device memory. CPU and GPU runs use the same initialization profile and seed,
though floating-point results can differ.

Use `--threads` to set CPU parallelism and `--seed` to choose the random start.
Their defaults are `1` and `42`. Iteration and convergence controls are `--iter`
and `--tole`. See `fastmixture2 --help` for all options.

Unsupervised PLINK fits initialize with up to 100,000 evenly distributed SNPs,
five SVD power iterations, and ALS with tolerance `1e-4` and at most 1,000
iterations. They proceed directly to safeguarded SQP/ZAL with depth 3 and no
mini-batch warm-up. CPU SQP statistics use float64 throughout. CUDA uses at most
8 approximate SQP iterations for `K <= 3` or 32 for larger K before the float64
tail. CUDA switches to float64 earlier when the likelihood gain reaches the
stopping tolerance. Convergence requires at least two float64 iterations after
mixed-precision updates.
Before stopping, an exact EM/QN check can recover progress missed by SQP.

For PLINK input, initialization and optimizer proposals clip Q to `[1e-5, 1 - 1e-5]`
and normalize each row to sum to one. These bounds apply before normalization.
The final entries remain positive but can fall slightly below `1e-5`.
P remains bounded by `[1e-5, 1 - 1e-5]`. The default `--tole`
is `1e-9` per observed genotype.
Beagle input retains its interior Q constraints and default tolerance `1e-9`.
Use an explicit `--tole` to override either default. Beagle fits retain their
existing warm-up policy.

Beagle fits use safeguarded observed-information updates with exact likelihood
checks and EM/QN rescue. Before convergence, an independent plain EM check must
show no gain above the existing stopping tolerance. An accepted gain restarts
the convergence window. CUDA applies these updates to both resident and streamed
likelihoods, so refinement also works when the input exceeds GPU memory.
Resident CUDA fits first use a bounded float32 EM/QN phase. Streamed fits enter
float64 refinement directly. CPU likelihood scoring uses row and block sums to
limit rounding drift on large panels.

### Supervised estimation

Fix reference ancestry while estimating allele frequencies and the remaining
ancestry proportions:

```bash
fastmixture2 --bfile cohort --K 5 --supervised populations.txt --out cohort.supervised
```

Use `--beagle cohort.beagle.gz` for likelihood input. Add `--gpu` with either
input format to run the updates on CUDA.

The supervision file contains one integer per sample in input order. Values
`1` through `K` identify reference populations, and `0` leaves a sample
unassigned. Include identifiers to check sample alignment:

```text
FID IID POP
family1 sample1 1
family2 sample2 0
```

FID/IID pairs and their order must match the PLINK FAM or Beagle header. A plain
one-column file is also accepted, but its sample order cannot be verified. At
least one sample must have a nonzero label. Supervised CPU likelihood runs
support up to 255 components, while CUDA supports `2 <= K <= 16`.

### Projection

Project new individuals onto fixed ancestral allele frequencies:

```bash
fastmixture2 --bfile new_samples --K 5 \
  --projection reference.P --out new_samples.projected
```

Projection estimates only Q and keeps the supplied P matrix fixed. It also
accepts Beagle input. Add `--gpu` for CUDA estimation.

PLINK projection starts from seeded random Q and proceeds directly to
safeguarded SQP/ZAL, without a mini-batch warm-up. The exact EM/QN rescue
remains available if a quadratic step stalls. Beagle projection retains its
existing warm-up policy.

An annotated reference P matrix is checked against the target marker order and
alleles before optimization:

```text
SNP A1 A2 POP1 POP2 POP3 POP4 POP5
rs1 A G 0.02 0.08 0.15 0.04 0.10
```

Direct, swapped, strand-complemented and complement-swapped allele pairs are
recognized. Swapped orientations are transformed as `P = 1 - P`. Marker IDs
and physical order must match exactly.

A/T and C/G variants are strand-ambiguous and rejected by default. Remove them
when harmonizing panels, or use `--allow-ambiguous` only when both panels are
known to share a strand convention. This option trusts the listed allele order
and records the assumption and accepted variant count in the log.

A plain numeric P matrix is also accepted, but its variants, order, strands
and counted alleles are assumed to match.

### Cross-validation

Cross-validation is available for unsupervised estimation:

```bash
fastmixture2 --bfile cohort --K 5 --cv 5 --out cohort.cv
fastmixture2 --beagle cohort.beagle.gz --K 5 --cv 5 --out cohort.gl.cv
```

Called-genotype CV reports one-half binomial deviance. Beagle CV withholds
complete likelihood triplets and reports mean held-out negative log marginal
likelihood. Compare K values with the same `--seed` and fold count. Lower error
is better.

Default CV starts each fold from a separate copy of the full-data estimate,
refits on training entries and scores held-out entries. It is fast but
approximate because the held-out entries influenced the starting estimate.
Add `--gpu` to accelerate refits and `--cv-tole` to change their convergence
tolerance.

Use `--exact-cv` to initialize each fold independently from its training entries:

```bash
fastmixture2 --bfile cohort --K 5 --cv 5 --exact-cv --gpu --out cohort.exact-cv
```

Exact CV repeats SVD/ALS on the CPU for every fold, so it is substantially
slower. `--gpu` accelerates the subsequent refits. Use default CV to scan K,
then confirm leading models with `--exact-cv` when independent initialization
is needed.

### Bootstrap uncertainty

Estimate Q standard errors with moving-block bootstrap refits:

```bash
fastmixture2 --bfile cohort --K 5 --bootstrap --out cohort
```

`--bootstrap` uses 200 replicates by default, or accepts a count such as
`--bootstrap 1000`. Each replicate resamples consecutive SNP blocks and takes
three safeguarded refit iterations from the full-data estimate. Accelerated
proposals are accepted only after checking the weighted likelihood. Otherwise,
an improving base EM update is used or the accepted state is retained. These standard
errors describe local refits, not fully converged bootstrap estimates. Results
are summarized online, so memory use does not grow with the replicate count.

For PLINK input, blocks stay within chromosomes and preserve each chromosome's
marker count. Their default length spans 10 cM on average, based on usable BIM
genetic-map spans. If map positions are absent or zero, set a marker count with
`--bootstrap-block 1500`. Beagle input always requires this option because it
lacks chromosome and map metadata. Its marker stream is treated as one segment:

```bash
fastmixture2 --beagle cohort.beagle.gz --K 5 --bootstrap 200 --bootstrap-block 1500
```

With `--gpu`, both the primary fit and bootstrap refits use CUDA. Packed
genotypes and Beagle likelihoods stay on the device when memory permits.
Larger inputs stream sampled markers through bounded buffers. Multiplicity
weights avoid duplicating resampled markers. Progress updates after each
refit iteration and completed replicate.
Projection errors are conditional on the supplied P matrix. Supervised
reference rows remain fixed and have zero Q uncertainty. Bootstrap and CV
cannot be requested together.

### Checkpointing

Resume long CPU or GPU runs from a checkpoint:

```bash
fastmixture2 --bfile cohort --K 5 --checkpoint run.ckpt --out cohort
fastmixture2 --bfile cohort --K 5 --resume run.ckpt --out cohort
```

Checkpoints are written atomically and bound to the input, supervision and
projection files. Joint fits store P/Q. Projection checkpoints store Q and
reuse the supplied P matrix. Resuming recomputes the exact data likelihood.

## Output

For `--out cohort --K 5 --seed 42`, fastmixture2 writes:

| File | Contents |
|---|---|
| `cohort.K5.s42.Q` | Sample ancestry proportions, with one row per sample |
| `cohort.K5.s42.P` | Ancestral allele frequencies, with one row per variant |
| `cohort.K5.s42.Q_se` | Bootstrap standard errors for Q when requested |
| `cohort.K5.s42.log` | Settings, convergence, likelihood and CV/bootstrap summaries |

Outputs are plain numeric matrices by default. Add `--write-info` for a header
and `FID IID` columns in Q or `SNP A1 A2` columns in P. Population columns are
named `POP1` through `POPK`:

```bash
fastmixture2 --bfile cohort --K 5 --write-info --out cohort
```

Use `--no-freqs` to omit P output. Projection never rewrites the supplied P
matrix. Output files are replaced together, and stale optional P or Q standard
error files with the same output stem are removed.

For PLINK input, P's `A1` is the BIM A1 allele counted by the model. For Beagle
input, it is Beagle allele2. Beagle sample labels are written to both FID and IID.

The console reports every called-genotype iteration and every fifth likelihood
iteration, with elapsed time since the previous report. Likelihood totals are
rounded to one decimal for display. Stopping uses the full-precision gains.
Warm-up is timed separately. A fit is reported as converged only after satisfying its stopping
criterion. Iteration limits, stalled optimization and numerical failures are
reported separately, with the best accepted parameters retained. CV summaries
identify folds that did not converge. Full settings and runtime details are
retained in the log.

ALS stores P/Q in float32 and forms small Gram matrices and contractions in
float64. It reuses promoted SVD factors within a 64 MiB cache budget. Larger
factors are promoted in tiles. Ill-conditioned systems use a bounded QR
reduction and a least-squares solve with relative rank threshold `1e-10`.

Components are not intrinsically ordered, so match them before comparing P/Q
across seeds. For final analyses, use multiple seeds and retain the converged
run with the highest log-likelihood.

## Development and tests

Output and likelihood-cache locks share a private `.fastmixture2.locks/`
folder beside their targets, following SWERGE's output-lock layout. Each
target has a stable lock file, so unrelated runs can proceed independently.
These small files remain after release to prevent races between waiting
processes. Finish runs from older versions before switching lock layouts.

The main code paths are:

| Module | Role |
| --- | --- |
| `main.py`, `fastmixture2.py` | CLI, run setup, CV, checkpoints and output publication |
| `utils.py` | PLINK/Beagle input, caches, SVD/ALS initialization and file locks |
| `functions.py`, `kernels.py` | CPU optimization, bootstrap and native-kernel dispatch |
| `em.pyx`, `sqp.pyx`, `shared.pyx`, `svd.pyx` | Compiled numerical kernels |
| `gpu.py` | Resident and streamed CUDA fitting and bootstrap |
| `tests/` | Installed-package numerical, IO and CPU/CUDA regression tests |

The code uses four-space indentation, a 100-character line limit and Ruff for
lint and import order. Helpers use camelCase names, short local variables and
concise one-line `###` comments. Comments inside functions have a blank line
before them, except immediately after the function header. Preserve this
spacing when formatting. Ruff removes it at the start of nested blocks.
Avoid semicolons in prose and comments.
Tests use `unittest.TestCase`, `subTest` for repeated cases and NumPy assertions.

Build a portable wheel and test the installed package:

```bash
python -m pip install --upgrade build cython ruff twine
ruff check .
FASTMIXTURE2_PORTABLE=1 python -m build
python tests/validate_distribution.py dist/*
python -m twine check dist/*
python -m pip install --force-reinstall dist/*.whl
python tests/run_tests.py --threads 1
python tests/run_tests.py --threads 2
```

The runner sets native threads before numerical imports and runs from a
temporary directory to test the installed wheel. CUDA tests skip when no usable
device is available. With GPU dependencies installed, use
`python tests/run_tests.py --require-cuda` to require a working CUDA device.

Routine CI uses one Ubuntu/Python 3.14 job for pull requests and pushes to
`main`. It builds and validates the distributions, checks Python/Cython source,
and runs the full suite with one and two threads. Feature-branch pushes do not
start a duplicate run. Use **Actions → build-and-test → Run workflow** before
release or for platform-sensitive changes to test Linux and macOS across
Python 3.10, 3.12 and 3.14. Source checks run once within that matrix.

The manual CUDA workflow requires a self-hosted Linux runner with the `x64`
and `gpu` labels and a CUDA 13-compatible NVIDIA driver. It fails if CUDA is unavailable. Before
release, run this workflow on the exact release commit and require the full
`--require-cuda` suite, including convergence regressions, to pass. Publishing
and release builds wait until a successful manual CUDA run exists for that
commit. Release wheels retain Python 3.10–3.14 coverage on Linux and macOS,
for both x86-64 and ARM64.

Source code, tests and workflows belong in the repository. Benchmarks, local
reports and generated files are ignored. Source distributions include the
tests and helpers. Wheels contain the runtime package and metadata.

## Citation

If you use fastmixture2, please cite:

TBA

## License

fastmixture2 is licensed under the
[GNU General Public License v3.0](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE).

## Authors

- Lisa Thunegard
- Jonas Meisner
