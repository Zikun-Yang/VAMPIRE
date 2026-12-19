```{image} _static/img/vampire_banner_light.png
:alt: VAMPIRE — VAriation and Motif Patterns In tandem REpeats
:class: only-light vampire-hero-banner
:width: 100%
```

```{image} _static/img/vampire_banner_dark.png
:alt: VAMPIRE — VAriation and Motif Patterns In tandem REpeats
:class: only-dark vampire-hero-banner
:width: 100%
```

<div class="vampire-badges">
  <a href="https://github.com/Zikun-Yang/VAMPIRE/stargazers"><img src="https://img.shields.io/github/stars/Zikun-Yang/VAMPIRE?style=flat&logo=GitHub&color=yellow" alt="Stars"></a>
  <a href="https://pypi.org/project/vampire-tr"><img src="https://img.shields.io/pypi/v/vampire-tr" alt="PyPI"></a>
  <a href="https://pepy.tech/project/vampire-tr"><img src="https://img.shields.io/pepy/dt/vampire-tr?logo=pypi" alt="PyPI Downloads"></a>
  <a href="https://vampire-tr.readthedocs.io/en/latest/index.html"><img src="https://readthedocs.org/projects/vampire-tr/badge/?version=latest" alt="Docs"></a>
  <a href="https://www.biorxiv.org/content/10.1101/2025.06.15.659631v1"><img src="https://img.shields.io/badge/bioRxiv-10.1101%2F2025.06.15.659631-b31b1b" alt="bioRxiv"></a>
</div>


```{toctree}
:hidden: true
:maxdepth: 1

installation
tutorials/index
cli/index
api/index
release-notes/index
contributing/index
references
```

# VAMPIRE - VAriation and Motif Patterns In tandem REpeats

VAMPIRE is a unified framework for *de novo* tandem repeat (TR) annotation and analysis. It systematically characterizes copy number variation, motif variation and structural variation within TR arrays.

By representing TR arrays as hierarchical motif compositions and quantifying copy-number changes, motif substitutions, and array restructuring across samples, VAMPIRE transforms raw sequence data into standardized, interpretable, and queryable repeat-variation matrices. Through its AnnData-based data model, VAMPIRE enables seamless integration with downstream analysis workflows.

Read [the documentation](https://vampire-tr.readthedocs.io/en/latest/index.html). Open an issue or create a pull request if you would like to contribute.

**Version:** v0.5.0

## Quick Start

Not sure where to begin? Select the workflow that matches your data:

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} CLI Quickstart & Parameter Guide
:link: tutorials/basic/cli_workflow
:link-type: doc

Hands-on guide to choosing commands and key parameters for your task.
:::

:::{grid-item-card} Annotate multiple TRs on genome
:link: cli/scan
:link-type: doc

*De novo* TR discovery from genome assembly (`vampire scan`).
:::

:::{grid-item-card} Annotate single TR locus across population
:link: cli/anno
:link-type: doc

TR variation profiling across samples at target loci (`vampire anno`).
:::

::::

## Walkthrough Analysis

Ready to dive deeper? Follow these step-by-step examples:

### Single locus

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} STR/VNTR analysis across populations
:link: tutorials/basic/wdr7_analysis
:link-type: doc

Example analysis of 69 bp VNTR in the intron of the gene WDR7 across human population.
:::

:::{grid-item-card} Centromere and satellites analysis and visualization
:link: tutorials/basic/cen1_analysis
:link-type: doc

Example analysis and visualization of the centromere region of T2T-CHM13v2.0 chromosome 1.
:::

::::

## News

```{include} news.md
:start-after: '<!-- marker: after prelude -->'
:end-before: '<!-- marker: before old news -->'
```

