# fastmixture2 (v2.2.0)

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

Use Python 3.11+. PyPI wheels support Linux (glibc) and macOS 15+ on x86-64
and ARM64, with AVX-512, AVX2, and NEON where available. For CUDA, use
`python -m pip install 'fastmixture2[gpu-cuda13]'` with a compatible NVIDIA
driver and pass `--gpu` when fitting.

```bash
python -m pip install fastmixture2
```

Build from source for native CPU tuning. Install a C compiler and OpenMP
(`brew install libomp` on macOS).

```bash
git clone https://github.com/MeisnerLab/fastmixture2.git
cd fastmixture2
python -m pip install .
```

Use `python -m pip install '.[gpu-cuda13]'` for a CUDA source build.
For Conda, run `conda env create -f environment-cpu.yml` or use
`environment-gpu.yml` and activate `fastmixture2-cpu` or `fastmixture2-gpu`.
With [uv](https://docs.astral.sh/uv/), use `uv pip install` with the same arguments.

## Quick start

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --out cohort
fastmixture2 --beagle cohort.beagle.gz --K 5 --threads 8 --out cohort.gl
fastmixture2 --bfile chr{1..22} --K 4 5 6 --seed 42 43 --restarts 2 --threads 8 --out cohort
```

`--bfile` accepts one SNP-major PLINK prefix or ordered chromosome prefixes.
The FAM files must have the same FID/IID pairs in the same order. `--beagle`
accepts gzipped ANGSD Beagle likelihoods.

Lists of K values and seeds run every combination sequentially. Fits share
the loaded data and reuse common initialization work where possible. Each
fit has its own outputs and log. For each K, keep the converged fit with the
highest log-likelihood and align components before comparing Q or P.

Both devices support K from 1 to 128. Remove monomorphic and uninformative
variants before fitting. Missing calls and uniform likelihood triplets
contribute no information. Unsupervised fits use SVD/ALS by default.
`--random-init` uses random P/Q starts for the fit and any `--exact-cv` folds.

Defaults are `--threads 1`, `--seed 42`, `--iter 1000` and `--tole 1e-10`.
Match `--threads` to your CPU allocation; on streamed `--gpu` runs, extra
threads also stage host tiles asynchronously. Iteration limits and likelihood
tolerances apply per fit stage. The tolerance is mean likelihood gain per
informative entry. See `fastmixture2 --help` for all options.

### Scratch and Beagle caches

Use `TMPDIR` or `SLURM_TMPDIR` for disk-backed scratch with space for input,
initialization and outputs. For shared filesystems, copy the panel once to
node-local disk and use its local prefixes. Recognized bucket mounts stage
mapped input once per command and publish each fit's outputs after it finishes.
Bucket output requires file replacement support.

Use `--gl-cache FILE` to reuse parsed Beagle data across commands or
`--save-gl-cache` to use `OUTPUT.gl.npy`. The cache uses about
`12 × variants × samples` bytes and stores sample and variant metadata
alongside it so `--write-info`, `--supervised` and `--projection` avoid
rereading the gzipped Beagle input. Invalid caches are rebuilt.

### Supervised estimation

Estimate P jointly with Q for unassigned samples, keeping reference Q rows fixed.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --supervised populations.txt --out cohort.supervised
```

Use labels `1` through `K` for references and `0` for unassigned samples.
Provide at least one reference. Supply labels in sample order or use
`FID IID POP` columns to validate the order. Use each Beagle sample label
as both FID and IID.

### Projection

Estimate Q for new samples with fixed reference P. Use `--write-info` when
fitting the reference panel so projection can check marker IDs and alleles.
Projection accepts multiple seeds with the K of the reference P.

```bash
fastmixture2 --bfile reference --K 5 --threads 8 --write-info --out reference
fastmixture2 --bfile new_samples --K 5 --threads 8 \
  --projection reference.K5.s42.P --out new_samples.projected
```

Use the same markers in order. Annotated P files include `SNP A1 A2` and
support allele swaps and strand complements. Remove ambiguous A/T and C/G
variants or use `--allow-ambiguous` when both panels share a strand convention.
Numeric P files assume matching alleles.

### Cross-validation

Compare K values using the same seed and number of folds. Lower scores are better.

```bash
fastmixture2 --bfile cohort --K 4 5 6 --threads 8 --seed 42 --cv 5 --out cohort.cv
```

CV for unsupervised fits starts from the full-data estimates by default.
Use `--exact-cv` for independent training-only starts, `--cv-tole` for fold
tolerance and `--K 1` for a pooled-frequency baseline. PLINK scores use half
binomial deviance and Beagle scores use mean negative log marginal likelihood.
Check fold convergence in the log. Mapped CPU CV can use an extra BED-sized
scratch file.

### Bootstrap uncertainty

Estimate Q standard errors by resampling blocks of neighboring SNPs.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --bootstrap 200 --bootstrap-block 1500 --out cohort
```

`--bootstrap` defaults to 200 replicates with up to three iterations each.
Use `--bootstrap-iter` and `--bootstrap-tole` to control refits. PLINK blocks
stay within chromosomes and average 10 cM with a usable BIM map.
`--bootstrap-block` sets the length in SNPs and is required for PLINK without
a usable map and for Beagle. Projection conditions on P. Fixed reference
rows have zero standard error. Run bootstrap and CV separately.

### Restarts

`--restarts N` (default 0) applies independently to every unsupervised K and
seed. Each round tries a Q permutation and, at K ≥ 3, a merge/split proposal.
K = 1 skips restarts. Each fit keeps its best full-data likelihood and records
the choice in its log.

### Checkpointing

Save accepted estimates and resume an interrupted fit.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 --checkpoint run.ckpt --out cohort
fastmixture2 --bfile cohort --K 5 --threads 8 --resume run.ckpt --out cohort
```

Checkpoint and resume require one K and seed. Resume with the same input files,
mode, K and seed. Use `--restarts` to add rounds after the resumed fit.

## Output

The table shows the files for `--out cohort --K 5 --seed 42`.

| File | Contents |
| --- | --- |
| `cohort.K5.s42.Q` | Ancestry proportions, one row per sample |
| `cohort.K5.s42.P` | Allele frequencies, one row per variant |
| `cohort.K5.s42.Q_se` | Q standard errors when bootstrap is requested |
| `cohort.K5.s42.log` | Settings, timing, convergence, likelihood and optional analysis summaries |

Rows follow input order. `--write-info` adds headers and IDs. P gives the
frequency of BIM A1 for PLINK and allele2 for Beagle. Projection and `--no-freqs` omit P.
Use separate `--out` prefixes for concurrent fits with the same K and seed.

## Authors and license

Lisa Thunegard and Jonas Meisner. Developed at **MeisnerLab** and distributed
under the [GNU General Public License v3.0](https://github.com/MeisnerLab/fastmixture2/blob/main/LICENSE).
