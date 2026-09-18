# fastmixture2 (v2.0.0)

[![Tests](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml/badge.svg)](https://github.com/MeisnerLab/fastmixture2/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**fastmixture2** estimates individual ancestry proportions (Q) and ancestral
allele frequencies (P) from PLINK genotypes or ANGSD Beagle likelihoods.
It combines SVD/ALS initialization with safeguarded maximum-likelihood
estimation on CPU and NVIDIA GPU, using Q-first SQP/ZAL updates.

## Installation

Requires **Python 3.10+** and a C compiler with OpenMP support.
On macOS, install OpenMP with `brew install libomp`.

```bash
git clone https://github.com/MeisnerLab/fastmixture2.git
cd fastmixture2
python -m pip install .
```

For NVIDIA GPU support, install the CUDA 13 extra instead. A compatible NVIDIA
driver is required:

```bash
python -m pip install '.[gpu-cuda13]'
```

Conda environments are provided in [environment-cpu.yml](environment-cpu.yml)
and [environment-gpu.yml](environment-gpu.yml):

```bash
conda env create --file environment-cpu.yml
conda activate fastmixture2-cpu
```

## Usage

Estimate five ancestry components with eight CPU threads:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --out cohort
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 --out cohort.gl
```

- `--bfile` takes the shared prefix of SNP-major PLINK `.bed`, `.bim` and `.fam`
  files. Missing genotypes are supported.
- `--beagle` takes a gzipped ANGSD Beagle file. Likelihood triplets are normalized
  internally. Exactly uniform triplets contribute no ancestry information.

Apply sample and variant QC before fitting. Use multiple `--seed` values and
retain the converged run with the highest log-likelihood for each K. Components
are not ordered, so match them before comparing runs.

Add `--gpu` with either input format for CUDA estimation:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --gpu --out cohort.gpu
```

CUDA supports `2 <= K <= 16` for unsupervised estimation, supervision,
projection, CV and bootstrap. Data stay on the device when memory permits and
stream in blocks otherwise. CPU PLINK fits support `2 <= K <= 128`.
CPU and GPU results can differ through floating-point arithmetic.

Defaults are `--threads 1`, `--seed 42`, `--iter 1000` and `--tole 1e-9`.
The tolerance is scaled by informative sample–variant entries. Check the log
for convergence before using a fit. See `fastmixture2 --help` for all options.

### Likelihood caching

Reuse a Beagle cache across K and seed runs to avoid repeated decompression:

```bash
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 \
  --gl-cache cohort.gl.npy --out cohort.gl
```

The cache stores all three normalized likelihoods as float32 and needs about
`12 × variants × samples` bytes. It is rebuilt if invalid or its source changes.
Caching is optional.

### Supervised estimation

Fix reference ancestry while estimating P and the remaining Q rows:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --supervised populations.txt --out cohort.supervised
```

Supply one population label per sample in input order. Labels `1` through `K`
identify reference populations, and `0` leaves a sample unassigned. At least
one reference sample is required. Include identifiers to verify sample order:

```text
FID IID POP
family1 sample1 1
family2 sample2 0
```

A one-column label file is also accepted, but its sample order cannot be
verified. For Beagle input, use each sample label as both FID and IID.

### Projection

Estimate Q for new samples while keeping reference allele frequencies fixed:

```bash
fastmixture2 --bfile new_samples --K 5 --threads 8 \
  --projection reference.P --out new_samples.projected
```

Use an annotated P matrix to verify marker order and allele alignment:

```text
SNP A1 A2 POP1 POP2 POP3 POP4 POP5
rs1 A G 0.02 0.08 0.15 0.04 0.10
```

Marker IDs and order must match exactly. Swapped and strand-complemented
alleles are handled automatically. A/T and C/G variants are rejected by
default. Use `--allow-ambiguous` only when both panels share a strand convention.
A plain numeric P matrix is accepted, but marker and allele alignment cannot
be checked. Generate annotated reference matrices with `--write-info`.

Supervision and projection also accept `--beagle` and `--gpu`.

### Cross-validation

Compare K values using the same seed and fold count. Lower error is better:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --seed 42 --cv 5 --out cohort.cv
```

CV is available for unsupervised fits with either input format. Default CV
refits each training fold from the full-data estimate. It is approximate
because held-out entries influenced initialization. Add `--exact-cv` for
independent initialization from each training fold.

PLINK CV reports one-half binomial deviance. Beagle CV withholds complete
triplets and reports mean held-out negative log marginal likelihood. The log
identifies folds that did not converge. Adjust fold tolerance with `--cv-tole`.
With `--gpu`, refits run on CUDA. Exact CV initialization remains on CPU.

### Bootstrap uncertainty

Estimate Q standard errors by resampling consecutive SNP blocks:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --bootstrap 200 --bootstrap-block 1500 --out cohort
```

`--bootstrap` defaults to 200 replicates. Each replicate takes three
safeguarded refit iterations from the full-data estimate. These are local
uncertainty estimates, not fully converged bootstrap estimates.

For PLINK input, blocks stay within chromosomes. Without `--bootstrap-block`,
block lengths average 10 cM using BIM genetic-map spans. Set a block length in
SNPs when map positions are absent or zero. Beagle input always requires
`--bootstrap-block` and treats the marker stream as one segment.

Add `--gpu` for CUDA refits. Projection errors are conditional on the supplied
P matrix. Supervised reference samples have zero Q uncertainty. Bootstrap and
CV must be run separately.

### Checkpointing

Save accepted estimates and resume an interrupted CPU or GPU fit:

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --checkpoint run.ckpt --out cohort
fastmixture2 --bfile cohort --K 5 --threads 8 --resume run.ckpt --out cohort
```

Keep the same input, supervision and projection files when resuming.

## Output

For `--out cohort --K 5 --seed 42`:

| File | Contents |
| --- | --- |
| `cohort.K5.s42.Q` | Ancestry proportions, one row per sample |
| `cohort.K5.s42.P` | Allele frequencies, one row per variant |
| `cohort.K5.s42.Q_se` | Q standard errors when bootstrap is requested |
| `cohort.K5.s42.log` | Settings, likelihood, convergence and CV/bootstrap summaries |

Matrices follow input order, with one column per component. Add `--write-info`
for headers and sample/variant identifiers. Use `--no-freqs` to omit P output.
Projection does not write P. P represents the frequency of BIM A1 for PLINK
input and allele2 for Beagle input.

The log distinguishes convergence, iteration limits, stalled optimization and
numerical failure. Unsuccessful fits retain the best accepted parameters.

## Authors and license

Lisa Thunegard and Jonas Meisner. Developed at **MeisnerLab** and distributed
under the [GNU General Public License v3.0](LICENSE).
