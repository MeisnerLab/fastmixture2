# fastmixture2 (v2.1.1)

<p align="center">
  <img src="assets/fastmixture2-logo-small-wordmark.png" alt="fastmixture2 logo" width="300">
</p>

<p align="center">
  <a href="https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml"><img src="https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <a href="https://pypi.org/project/fastmixture2/"><img src="https://img.shields.io/pypi/v/fastmixture2.svg" alt="PyPI"></a>
  <a href="https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="License: GPL v3"></a>
</p>

`fastmixture2` estimates ancestry proportions (`Q`) and ancestral allele
frequencies (`P`) by maximum likelihood from PLINK genotypes or ANGSD Beagle
genotype likelihoods. It supports unsupervised, supervised and projection modes
on CPU and NVIDIA CUDA.

## Installation

Use Python 3.11 or newer. PyPI wheels support Linux (glibc) and macOS 15+ on
x86-64 and ARM64, with AVX2 and NEON where available.

```bash
python -m pip install fastmixture2
```

CUDA 13 requires a compatible NVIDIA driver. Install the CUDA extra and add
`--gpu` when fitting.

```bash
python -m pip install 'fastmixture2[gpu-cuda13]'
```

For native CPU tuning, build from source with a C compiler and OpenMP
(`brew install libomp` on macOS).

```bash
git clone https://github.com/MeisnerLab/fastmixture2.git
cd fastmixture2
python -m pip install .
```

Use `python -m pip install '.[gpu-cuda13]'` for a CUDA source build. For Conda,
create the environment from the cloned repository.

```bash
conda env create --file environment-cpu.yml
conda activate fastmixture2-cpu
```

For GPU use, select `environment-gpu.yml` and activate `fastmixture2-gpu`.
In a [uv](https://docs.astral.sh/uv/) environment, use `uv pip install` with
the same package or source arguments.

## Quick start

Run an unsupervised fit with five ancestry components.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --out cohort
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 --out cohort.gl
```

`--bfile` takes SNP-major PLINK prefixes (`.bed`, `.bim`, `.fam`). `--beagle`
takes gzipped ANGSD Beagle likelihoods.

To fit chromosomes jointly, pass their prefixes in order. The shell expands
`chr{1..22}` to `chr1 chr2 … chr22`.

```bash
fastmixture2 --bfile chr{1..22} --K 5 --threads 8 --out cohort
```

FID/IID pairs and sample order must match across FAM files. Variant order
follows the supplied prefixes.

Apply sample and variant QC before fitting. Remove monomorphic markers and
markers without informative observations before SVD/ALS initialization.
Missing genotypes and exactly uniform Beagle likelihoods contribute no
information to the fit.

For each K, try several `--seed` values and keep the converged fit with the
highest log-likelihood. Align components before comparing Q or P across runs.
Unsupervised fits use SVD/ALS initialization by default. Use `--random-init`
for random Q and P in the main fit and any `--exact-cv` folds.

CPU and CUDA support `1 <= K <= 128` for both input formats. Large inputs are
processed in blocks. Total memory depends on panel size and K.

Defaults are `--threads 1`, `--seed 42`, `--iter 1000` and `--tole 1e-10`.
Match `--threads` to your CPU allocation, including for CUDA fits. The iteration
limit and tolerance (mean log-likelihood gain per informative entry) apply per
refinement stage. See `fastmixture2 --help` for all options.

### Scratch storage

`fastmixture2` stages mapped BED files and likelihood caches from recognized
bucket mounts to local scratch once per run. If `--out` is on such a mount, it
writes results locally and publishes them after the analysis completes. Local
inputs are read directly, including files localized by dsub.

Scratch placement is automatic. Set `TMPDIR` or `SLURM_TMPDIR` to prefer a
local disk. The directory containing `--out` is also a candidate. On Linux,
scratch selection skips recognized bucket mounts and avoids RAM-backed storage
for large or unknown-size files. Allow space for staged inputs, initialization
and results.

### Beagle cache

Use `--gl-cache` to reuse parsed Beagle likelihoods across K values or seeds.

```bash
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 \
  --gl-cache cohort.gl.npy --out cohort.gl
```

The cache uses about `12 × variants × samples` bytes. Invalid caches are rebuilt.

### Supervised estimation

Estimate P jointly with Q for unassigned samples, keeping reference Q rows fixed.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --supervised populations.txt --out cohort.supervised
```

Supply labels in sample order. Use `1` through `K` for reference populations
and `0` for unassigned samples. Include at least one reference sample and use
IDs to validate sample order.

```text
FID IID POP
family1 sample1 1
family2 sample2 0
```

Use each Beagle sample label as both FID and IID. A one-column label file
assumes input sample order.

### Projection

Estimate Q for new samples with fixed reference P. Use `--write-info` when
fitting the reference panel so projection can check marker IDs and alleles.

```bash
fastmixture2 --bfile reference --K 5 --threads 8 --write-info --out reference
fastmixture2 --bfile new_samples --K 5 --threads 8 \
  --projection reference.K5.s42.P --out new_samples.projected
```

An annotated P file has one column per component after `SNP`, `A1` and `A2`.

```text
SNP A1 A2 POP1 POP2 POP3 POP4 POP5
rs1 A G 0.02 0.08 0.15 0.04 0.10
```

Use the same markers in the same order in both panels. Projection handles
allele swaps and strand complements for annotated P. Remove strand-ambiguous
A/T and C/G variants or use `--allow-ambiguous` if both panels share a strand
convention. Numeric P matrices assume matching markers, order and alleles.

### Cross-validation

Compare K values using the same seed and number of folds. Lower scores are better.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --seed 42 --cv 5 --out cohort.cv
```

By default, unsupervised CV warm-starts each fold from the full-data fit,
which has seen the held-out entries. Use `--exact-cv` to initialize each fold
from its training entries on CPU, including for CUDA refits. Adjust the fold
tolerance with `--cv-tole`. Use `--K 1` as a pooled-frequency baseline.

PLINK scores use half the binomial deviance over held-out calls. Beagle scores
use mean negative log marginal likelihood over held-out nonuniform triplets.
Check fold convergence in the log before comparing scores.

### Bootstrap uncertainty

Estimate Q standard errors by resampling blocks of neighboring SNPs.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --bootstrap 200 --bootstrap-block 1500 --out cohort
```

`--bootstrap` defaults to 200 replicates with up to three iterations each for
local uncertainty estimates. Set the refit limit with `--bootstrap-iter` and
early stopping with `--bootstrap-tole`.

PLINK blocks stay within chromosomes and average 10 cM with a usable BIM map.
Use `--bootstrap-block` to set the length in SNPs. This is required for PLINK
without a usable map and for Beagle, which is treated as one segment.

Projection standard errors are conditional on P. Fixed reference Q rows have
zero standard error. Run bootstrap and CV separately.

### Restarts

Try additional unsupervised fits with `--restarts N` (default 0).

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --restarts 6 --out cohort
```

Each round adds up to two full-data refits from a Q permutation and, at K ≥ 3,
a merge/split proposal. The run keeps the fit with the highest full-data
log-likelihood. Restarts are skipped at K = 1.

### Checkpointing

Save accepted estimates and resume an interrupted fit.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --checkpoint run.ckpt --out cohort
fastmixture2 --bfile cohort --K 5 --threads 8 --resume run.ckpt --out cohort
```

Resume with the same input files, mode, K and seed. Use `--restarts` to add
rounds after the resumed fit.

## Output

The table shows the files for `--out cohort --K 5 --seed 42`.

| File | Contents |
| --- | --- |
| `cohort.K5.s42.Q` | Ancestry proportions, one row per sample |
| `cohort.K5.s42.P` | Allele frequencies, one row per variant |
| `cohort.K5.s42.Q_se` | Q standard errors when bootstrap is requested |
| `cohort.K5.s42.log` | Settings, likelihood, convergence and CV/bootstrap summaries |

Rows follow input order and columns correspond to components. `--write-info`
adds headers and IDs. P is the frequency of BIM A1 for PLINK and allele2 for
Beagle. Projection and `--no-freqs` omit P.

Use separate `--out` prefixes for concurrent runs with the same K and seed.
The log records scratch locations and initialization details.

## Authors and license

Lisa Thunegard and Jonas Meisner. Developed at **MeisnerLab** and distributed
under the [GNU General Public License v3.0](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE).
