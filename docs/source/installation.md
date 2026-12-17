# Installation

::::{tab-set}

:::{tab-item} Pip (Recommended)
:sync: pip

Install VAMPIRE from PyPI (optionally inside a dedicated `conda`/`mamba` environment):

```console
$ mamba create -n vampire python=3.12 -y
$ mamba activate vampire
$ pip install vampire-tr
```

Or install directly into an existing Python 3.10–3.12 environment:

```console
$ pip install vampire-tr
```
:::

:::{tab-item} Apptainer / Singularity
:sync: singularity

Pull the prebuilt container image from Docker Hub:

```console
$ apptainer pull docker://zikunyang/vampire-tr:latest
$ apptainer exec vampire-tr_latest.sif vampire --help
```

*(Replace `apptainer` with `singularity` on older HPC clusters.)*

Or build from the definition file (pass `--build-arg CONDA_MIRROR=cn` inside China):

```console
$ git clone https://github.com/Zikun-Yang/VAMPIRE.git
$ cd VAMPIRE
$ apptainer build vampire-tr_latest.sif vampire.def
$ apptainer exec vampire-tr_latest.sif vampire --help
```
:::

:::{tab-item} Docker
:sync: docker

Pull and run the Docker image, mounting your working directory into `/data`:

```console
$ docker pull zikunyang/vampire-tr:latest
$ docker run --rm zikunyang/vampire-tr:latest vampire --version
$ docker run --rm -v "$PWD":/data -w /data zikunyang/vampire-tr:latest \
    vampire scan -t 8 input.fa.gz output/scan_prefix
```
:::

::::

## Requirements

VAMPIRE requires Python 3.10–3.12. Core dependencies (including `polars`, `numpy`, `plotly`, `anndata`, `biopython`, `pysam`, `parasail`, etc.) are installed automatically when installing via `pip`. Prebuilt wheels include the compiled Rust extension (`vampire._core`); building from source additionally requires a Rust toolchain (`cargo` and `maturin`).

Optional `--gpu` acceleration for `vampire scan` and `vampire anno` requires an NVIDIA GPU with a working CUDA driver (no separate `nvcc` installation is required; bundled PTX and NVRTC kernels are loaded automatically, and VAMPIRE falls back cleanly to CPU if no GPU is available).

## Verification

After installation, verify the installed version and available subcommands:

```console
$ vampire --version
$ vampire --help
```

You should see `vampire 0.5.0` and the list of available subcommands (`scan`, `anno`, `generator`, `evaluate`, `refine`, `identity`).
