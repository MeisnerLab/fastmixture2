# fastmixture2 (v2.3.0)

<p align="center">
  <img src="https://raw.githubusercontent.com/MeisnerLab/fastmixture2/main/assets/fastmixture2-logo-small-wordmark.png" alt="fastmixture2 logo" width="300">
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

## Citation
Please cite our preprint on [BioRxiv](https://www.biorxiv.org/content/10.64898/2026.11.30.770199v1).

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
Match `--threads` to your CPU allocation. On streamed `--gpu` runs, extra
threads also stage host tiles asynchronously. Iteration limits and likelihood
tolerances apply per fit stage. The tolerance is mean likelihood gain per
informative entry. See `fastmixture2 --help` for all options.

## Modes and options

`fastmixture2` runs in one of three mutually exclusive estimation modes (unsupervised
by default), with optional cross-validation, bootstrap standard errors and
checkpointing.

| Mode | Trigger | Mode-specific options | Compatible add-ons |
| --- | --- | --- | --- |
| **Unsupervised** | *(default)* | `--random-init`, `--restarts`, `--cv`, `--exact-cv`, `--cv-tole` | `--bootstrap`, `--checkpoint` / `--resume` |
| **Supervised** | `--supervised FILE` | — | `--bootstrap`, `--checkpoint` / `--resume` |
| **Projection** | `--projection FILE` | `--allow-ambiguous` | `--bootstrap`, `--checkpoint` / `--resume` |

All modes accept `--bfile` or `--beagle`, `--K` (`1`–`128`), `--threads`, `--seed`,
`--gpu`, `--iter`, `--tole`, `--out`, `--write-info` and `--no-freqs` (projection
always omits `P`).

### Scratch and Beagle caches

Use `TMPDIR` or `SLURM_TMPDIR` for disk-backed scratch with space for input,
initialization and outputs. For shared filesystems, copy the panel once to
node-local disk and use its local prefixes. Recognized bucket mounts stage
mapped input once per command and publish each fit's outputs after it finishes.
Bucket output requires file replacement support.

- `--gl-cache FILE` — Read or write an explicit parsed Beagle cache (`--beagle` only).
- `--save-gl-cache` — Reuse or create `OUTPUT.gl.npy` as the Beagle cache (`--beagle` only).

The cache uses about `12 × variants × samples` bytes and stores sample, variant
and pooled-frequency metadata alongside it so `--write-info`, `--supervised` and
`--projection` avoid rereading the gzipped Beagle input. Invalid caches are rebuilt.

### Supervised estimation

Estimate P jointly with Q for unassigned samples, keeping reference Q rows fixed.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --supervised populations.txt --out cohort.supervised
```

- `--supervised FILE` — Population assignment file with labels `1`..`K` for
  references and `0` for unassigned samples (at least one reference required).
- Supply labels in sample order or use `FID IID POP` columns to validate order
  (use each Beagle sample label as both `FID` and `IID`).
- Supports `--bootstrap` (fixed reference rows have zero standard error) and
  `--checkpoint` / `--resume`. Not compatible with `--random-init`, `--restarts`
  or `--cv`.

### Projection

Estimate Q for new samples against fixed reference P. Use `--write-info` when
fitting the reference panel so projection can check marker IDs and alleles.

```bash
fastmixture2 --bfile reference --K 5 --threads 8 --write-info --out reference
fastmixture2 --bfile new_samples --K 5 --threads 8 \
  --projection reference.K5.s42.P --out new_samples.projected
```

- `--projection FILE` — Fixed reference P file matching the target markers in
  order. Accepts multiple `--seed` values at the single `K` of `P`.
- `--allow-ambiguous` — Trust listed allele order for strand-ambiguous A/T and
  C/G variants in annotated `P` files (otherwise remove them).
- Annotated `P` files (`SNP A1 A2`) handle allele swaps and strand complements,
  while plain numeric `P` files assume matching counted alleles.
- Omits `P` output and supports `--bootstrap` (conditioned on `P`) and
  `--checkpoint` / `--resume`. Not compatible with `--random-init`, `--restarts`
  or `--cv`.

### Cross-validation

Compare K values in unsupervised mode using the same seed and number of folds.
Lower scores are better.

```bash
fastmixture2 --bfile cohort --K 4 5 6 --threads 8 --seed 42 --cv 5 --out cohort.cv
```

- `--cv INT` — Number of entry-masked folds (at least `2`, unsupervised only,
  cannot be combined with `--bootstrap`). Starts from full-data estimates by default.
- `--exact-cv` — Fit each fold independently from training-only starts instead of
  warm-starting from the full-data fit (respects `--random-init`).
- `--cv-tole FLOAT` — Fold convergence tolerance (default `1e-7`).

Use `--K 1` for a pooled-frequency baseline. PLINK scores use half binomial
deviance and Beagle scores use mean negative log marginal likelihood. Check fold
convergence in the log. Mapped CPU CV can use an extra BED-sized scratch file.

### Bootstrap uncertainty

Estimate Q standard errors in any mode by resampling blocks of neighboring SNPs.

```bash
fastmixture2 --bfile cohort --K 5 --threads 8 \
  --bootstrap 200 --bootstrap-block 1500 --out cohort
```

- `--bootstrap [INT]` — Number of moving-block replicates (default `200`, at
  least `2`, cannot be combined with `--cv`).
- `--bootstrap-block INT` — Block length in SNPs. Defaults to ~10 cM within
  chromosomes when PLINK `.bim` has a usable genetic map, and is required for
  unmapped PLINK and for `--beagle`.
- `--bootstrap-iter INT` — Maximum SQP/ZAL iterations per replicate (default `3`).
- `--bootstrap-tole FLOAT` — Optional early-stopping likelihood tolerance per
  replicate (disabled by default).

Projection conditions on fixed `P`. Fixed supervised reference rows have zero
standard error.

### Restarts

Escape local optima in unsupervised fits by running structured perturbation rounds.

- `--restarts INT` — Restart rounds per unsupervised `K` and seed (default `0`,
  skipped at `K = 1`, unsupervised only).
- Each round tests a `Q` permutation and, at `K ≥ 3`, a merge/split proposal,
  keeping the highest full-data log-likelihood and recording the selection in the log.

### Checkpointing

Save accepted optimizer states and resume an interrupted single fit or
multi-K/multi-seed batch.

```bash
fastmixture2 --bfile cohort --K 4 5 --seed 42 43 --threads 8 \
  --checkpoint run.ckpt --out cohort
fastmixture2 --bfile cohort --K 4 5 --seed 42 43 --threads 8 \
  --resume run.ckpt --out cohort
```

- `--checkpoint FILE` — Atomically save accepted state every `25` iterations or
  `10` minutes. Multi-fit batches store a manifest in `FILE` and active fit state
  in `FILE.fit.npz`.
- `--resume FILE` — Continue from a saved checkpoint or batch manifest (skipping
  verified completed fits) using the same inputs, mode, options, `--K` and `--seed`.
  Updates `FILE` in place unless a new `--checkpoint` path is also given.
- Use `--restarts` on a single resumed fit to run additional restart rounds after
  convergence.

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
