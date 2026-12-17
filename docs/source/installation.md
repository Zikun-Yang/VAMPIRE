# Installation

::::{tab-set}

:::{tab-item} Pip / Mamba (Recommended)
:sync: pip

Install VAMPIRE using pip:

```console
$ pip install vampire-tr
$ mamba install vampire-tr
```
:::

:::{tab-item} Singularity
:sync: singularity

Pull the prebuilt Singularity image:

```console
$ singularity pull docker://zikunyang/vampire-tr:latest
$ singularity exec vampire-tr_latest.sif vampire --help
```

Build from definition file:

```console
$ git clone https://github.com/Zikun-Yang/VAMPIRE.git
$ cd VAMPIRE
$ singularity build vampire-tr_latest.sif vampire.def
$ singularity exec vampire-tr_latest.sif vampire --help
```
:::

:::{tab-item} Docker
:sync: docker

```console
$ docker pull zikunyang/vampire-tr:latest
$ docker run -it --name vampire-tr zikunyang/vampire-tr:latest
$ docker exec vampire-tr vampire --help
```
:::

::::

## Requirements

VAMPIRE requires Python 3.10–3.12. Core dependencies (including `polars`, `numpy`, `plotly`, `anndata`, `biopython`, `pysam`, etc.) are installed automatically when installing via `pip` or `mamba`. Building from source also requires a Rust toolchain (`cargo` and `maturin`). Optional `--gpu` acceleration requires an NVIDIA GPU with a working CUDA driver (no separate `nvcc` installation is needed; bundled PTX and NVRTC kernels are loaded automatically).

## Verification

After installation, verify that VAMPIRE is installed correctly:

```console
$ vampire --help
```
You should see the VAMPIRE help message with available commands.
