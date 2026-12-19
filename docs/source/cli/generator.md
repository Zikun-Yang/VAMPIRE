# generator

Generate simulated tandem repeat (TR) datasets from reference motifs with exact, statistically unbiased mutation and structural controls.

Powered by VAMPIRE's Rust core (`vampire._core`), `vampire generator` supports single- and multi-motif architectures (`block`, `ordered`, `interleaved`, `hor`, `pattern`), independent substitution/insertion/deletion rates, multi-base geometric indels, literal Ts/Tv bias, random flanking DNA, reverse-complement orientation, and multi-threaded population batch simulation.

## Usage

```bash
vampire generator -m <motif> ... -p <prefix> [options]
```

### Best Practice

```bash
# Reproducible multi-haplotype benchmark with realistic substitutions, indels, and fixed seed (-s)
vampire generator -m AACGTT AACGGT --mode hor -c 100 -r 0.03 -n 20 -t 4 -s 42 -p results/sim_hor
```

## Examples

```bash
# 1. Pure single-motif tandem repeat (1000 bp)
vampire generator -m GGC -l 1000 -r 0 -p output/pure_ggc

# 2. Compound multi-motif TR with ordered blocks and custom weights (75% / 25%)
vampire generator -m GGC GGT --mode ordered --weights 3 1 -l 5000 -r 0.05 -p output/ordered_tr

# 3. Higher-order repeat (HOR) with fine-grained rates, mean 2 bp indels, and human-like Ts/Tv
vampire generator -m AACGTT AACGGT AACGTG --mode hor -c 120 \
    --sub-rate 0.04 --ins-rate 0.01 --del-rate 0.01 --indel-ext-prob 0.5 --ts-tv 2.0 \
    -p output/hor_sim

# 4. Exact custom block recipe (including reverse-complement block) with random flanking DNA
vampire generator -m GGC GGT --pattern 0:30,1:15,-0:20 \
    --flank-left 500 --flank-right 500 --flank-gc 0.42 \
    -r 0.03 -p output/flanked_locus

# 5. Polymorphic population dataset (100 haplotypes, copy-number SD = 15) using 4 threads
vampire generator -m ACGTACGT -c 80 --copy-sd 15 -r 0.03 -n 100 -t 4 -p output/pop_tr
```

## Layout Modes (`--mode`)

When multiple motifs `(M0, M1, ...)` are given, `--mode` controls how they are arranged:

| Mode | Behavior | Example (`M0=AAA`, `M1=CCC`) |
| :--- | :--- | :--- |
| `block` *(default)* | Random contiguous motif blocks, aligned to integer motif boundaries with no adjacent duplicate motif blocks. Controlled by `--blocks`, `--weights`, `--min-block-copies`. | `AAA...AAA \| CCC...CCC \| AAA...AAA \| CCC...CCC` |
| `ordered` | Contiguous blocks strictly following input motif order, sized according to `--weights` (default uniform). | `AAA...AAA \| CCC...CCC` |
| `interleaved` | Monomer-level weighted random mixing; each copy independently samples a motif according to `--weights`. | `AAA CCC AAA AAA CCC AAA ...` |
| `hor` | Higher-order repeat tiling the input tuple `(M0 M1 ... Mk-1)` cyclically (reverse-complementing reverses both each monomer and the tuple order). | `(AAA CCC) (AAA CCC) (AAA CCC) ...` |
| `pattern` | Exact block recipe via `--pattern "<idx>:<copies>,..."` (prefix `-` for reverse-complement strand, e.g., `0:6,1:4,-0:4`). | 6×`M0` (+), 4×`M1` (+), 4×`rc(M0)` (-) |

## Example Run

Command:

```bash
vampire generator -m AACGTT AACGGT --pattern 0:6,1:4,-0:4 \
    --sub-rate 0.05 --ins-rate 0.02 --del-rate 0.02 --indel-ext-prob 0.5 --ts-tv 2.0 \
    --flank-left 20 --flank-right 20 -s 42 -p demo
```

### Per-copy ground truth (`demo.anno.tsv`)

| chrom | start | end | motif_id | ref_motif | orientation | sequence | cigar | n_sub | n_ins | n_del |
| :--- | ---: | ---: | ---: | :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| demo | 20 | 25 | 0 | AACGTT | + | AACTT | `3=1D2=` | 0 | 0 | 1 |
| demo | 25 | 31 | 0 | AACGTT | + | AACGTT | `6=` | 0 | 0 | 0 |
| demo | 31 | 37 | 0 | AACGTT | + | AACGTT | `6=` | 0 | 0 | 0 |
| demo | 37 | 43 | 0 | AACGTT | + | AACGTT | `6=` | 0 | 0 | 0 |
| demo | 43 | 49 | 0 | AACGTT | + | AATGTT | `2=1X3=` | 1 | 0 | 0 |
| demo | 49 | 55 | 0 | AACGTT | + | AACATT | `3=1X2=` | 1 | 0 | 0 |
| demo | 55 | 61 | 1 | AACGGT | + | AACGGT | `6=` | 0 | 0 | 0 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

### Per-block ground truth (`demo.anno_woMut.tsv`)

| chrom | start | end | motif_id | motif | orientation | copyNumber | ref_length | actual_length |
| :--- | ---: | ---: | ---: | :--- | :---: | ---: | ---: | ---: |
| demo | 20 | 55 | 0 | AACGTT | + | 6.000000 | 36 | 35 |
| demo | 55 | 79 | 1 | AACGGT | + | 4.000000 | 24 | 24 |
| demo | 79 | 100 | 0 | AACGTT | - | 4.000000 | 24 | 21 |

### TR locus intervals (`demo.bed`, always 0-based half-open)

```text
demo	20	100	AACGTT,AACGGT	14	+
```

## Indel Length & Mutation Rate Correspondence

### 1. Shortcut Mode vs Fine-Grained Mode

- **Shortcut mode** (`-r`, `--indel-ratio`, default `f = 0.2`):
  $$p_{\text{sub}} = r(1 - f), \quad p_{\text{ins}} = \frac{rf}{2}, \quad p_{\text{del}} = \frac{rf}{2}$$
  Set `--indel-ratio 0` for substitutions only.
- **Fine-grained mode** (`--sub-rate`, `--ins-rate`, `--del-rate`): specify any subset explicitly (omitted rates default to `0.0`, subject to $p_{\text{sub}} + p_{\text{del}} \le 1$). Mixing `-r` with any fine-grained rate is rejected with an error to avoid ambiguity.

### 2. `--indel-ext-prob` ($p_{\text{ext}}$) and Indel Length Distribution

Each triggered insertion or deletion has length $L \ge 1$ drawn from a shifted geometric distribution:

$$P(L = k) = (1 - p_{\text{ext}}) \cdot p_{\text{ext}}^{k - 1}, \quad k = 1, 2, 3, \dots$$

With mean $\mu = \frac{1}{1 - p_{\text{ext}}}$ and standard deviation $\sigma_L = \frac{\sqrt{p_{\text{ext}}}}{1 - p_{\text{ext}}}$ (to target a specific mean length $\mu$, set $p_{\text{ext}} = 1 - 1/\mu$):

| `--indel-ext-prob` ($p_{\text{ext}}$) | Expected Mean $\mu$ | Std Dev $\sigma_L$ | $P(L = 1)$ | $P(L \ge 2)$ | $P(L \ge 5)$ | 95th Percentile |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` *(default)* | `1.00 bp` | `0.00 bp` | 100.0% | 0.0% | 0.0% | 1 bp |
| `0.2` | `1.25 bp` | `0.56 bp` | 80.0% | 20.0% | 0.16% | 2 bp |
| `0.5` | `2.00 bp` | `1.41 bp` | 50.0% | 50.0% | 6.25% | 5 bp |
| `0.75` | `4.00 bp` | `3.46 bp` | 25.0% | 75.0% | 31.6% | 11 bp |
| `0.8` | `5.00 bp` | `4.47 bp` | 20.0% | 80.0% | 41.0% | 14 bp |
| `0.9` | `10.00 bp` | `9.49 bp` | 10.0% | 90.0% | 65.6% | 29 bp |

When `--max-indel-len` $= L_{\max}$ is also set, the capped expected length is $\mu_{\text{cap}} = \frac{1 - p_{\text{ext}}^{L_{\max}}}{1 - p_{\text{ext}}}$.

### 3. Event Rates vs Per-Reference-Base Edit Rates

By the Renewal Reward Theorem, each active decision step consumes $1 + p_{\text{del}}(\mu - 1)$ reference bases on average, giving exact per-reference-base rates:

$$\pi_{\text{sub}} = \frac{p_{\text{sub}}}{1 + p_{\text{del}}(\mu - 1)}, \quad \pi_{\text{ins}} = \frac{p_{\text{ins}} \mu}{1 + p_{\text{del}}(\mu - 1)}, \quad \pi_{\text{del}} = \frac{p_{\text{del}} \mu}{1 + p_{\text{del}}(\mu - 1)}$$

- When $p_{\text{ext}} = 0$ ($\mu = 1$), event rates and per-base rates are identical ($\pi = p$).
- Whenever $p_{\text{ins}} = p_{\text{del}}$ (including shortcut `-r` mode), $\pi_{\text{ins}} \equiv \pi_{\text{del}}$, so expected sequence length stays strictly balanced (`1:1`) for any `--indel-ext-prob`.
- Within a homogeneous motif block, deletions naturally carry across copy boundaries (stopping at block/flank boundaries) so even 1–3 bp motifs keep an unbiased geometric deletion distribution. Enabling `--keep-nonempty-copy` restricts deletions to retain at least 1 bp per copy (which intentionally truncates deletions on short motifs).

## Options

### I/O Options

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `-m, --motifs` | **Yes** | — | One or more reference motifs (`A`/`C`/`G`/`T`, case-insensitive) |
| `-p, --prefix` | **Yes** | — | Output path prefix (parent directories are created automatically) |
| `--name` | No | `basename(prefix)` | FASTA sequence ID prefix (`<name>` or `<name>_1..<name>_N`) |
| `--coord-system` | No | `0-based` | Annotation TSV coordinates: `0-based` (half-open) or `1-based` (closed, matching `anno`/`scan` TSVs) |
| `--skip-anno` | No | `False` | Only write `<prefix>.fa`, skipping TSV and BED outputs |

### Size & Structure Options

| Option | Default | Description |
|--------|---------|-------------|
| `-l, --length` | `1000` | Exact target TR length in bp (mutually exclusive with `-c` and `--pattern`) |
| `-c, --copy-number` | `None` | Target TR copy number, float allowed (mutually exclusive with `-l` and `--pattern`) |
| `--mode` | `block` | Multi-motif layout mode: `block`, `ordered`, `interleaved`, `hor`, or `pattern` |
| `--weights` | uniform | Relative motif weights (`> 0`, count must match `-m`) |
| `--blocks` | auto | Number of blocks in `block` mode |
| `--min-block-copies` | `2` | Minimum copies per block in `block` mode |
| `--pattern` | `None` | Exact recipe string `<motif_idx>:<copies>,...` (prefix `-` for reverse strand, e.g. `0:20,1:10,-0:15`) |
| `--revcomp-prob` | `0.0` | Probability in `[0, 1]` of reverse-complement orientation per block/sequence (ignored in `--mode pattern`, where `-idx` sets strand explicitly) |

### Mutation Model Options

| Option | Default | Description |
|--------|---------|-------------|
| `-r, --mutation-rate` | `0.0` | Shortcut total mutation event rate in `[0, 1]` (mutually exclusive with `--sub/ins/del-rate`) |
| `--indel-ratio` | `0.2` | Indel share `f` in shortcut `-r` mode (`sub=r*(1-f)`, `ins=del=r*f/2`; `0.0` = substitutions only) |
| `--sub-rate` | `None` | Fine-grained substitution event rate in `[0, 1]` (`sub + del <= 1`) |
| `--ins-rate` | `None` | Fine-grained insertion event initiation rate in `[0, 1]` |
| `--del-rate` | `None` | Fine-grained deletion event initiation rate in `[0, 1]` |
| `--indel-ext-prob` | `0.0` | Geometric indel extension probability in `[0, 0.95)`; mean length $= 1 / (1 - p)$ |
| `--max-indel-len` | `None` | Optional hard cap on single indel length (`>= 1`) |
| `--ts-tv` | `0.5` | Literal transition/transversion ratio `Ts/Tv` (`> 0`; `0.5` = uniform, `2.0` = human-like) |
| `--keep-nonempty-copy` | `False` | Keep at least 1 bp per copy under high deletion rates (may truncate deletions on short motifs) |

### Population, Flanking & General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-n, --num-seqs` | `1` | Number of independent sequences/haplotypes to generate |
| `--length-sd` | `0.0` | Standard deviation of TR length across sequences (`-l` mode, `-n > 1`) |
| `--copy-sd` | `0.0` | Standard deviation of TR copy number across sequences (`-c` mode, `-n > 1`) |
| `--flank-left` | `0` | Random non-repetitive left flanking DNA length (bp) |
| `--flank-right` | `0` | Random non-repetitive right flanking DNA length (bp) |
| `--flank-gc` | `0.5` | GC content of random flanking DNA in `[0, 1]` |
| `-s, --seed` | `42` | Random seed (`>= 0`, deterministic & thread-count independent) |
| `-t, --thread, --threads` | `1` | Worker threads for multi-sequence generation |
| `-j, --job` | `None` | Custom temporary job directory (default: auto-cleaned workspace in `$TMPDIR`; refuses existing non-empty directories) |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the job workspace (`$TMPDIR/vampire_<run_id>` or `-j/--job`) on exit |

## Output Files

- `<prefix>.fa` — 60 bp wrapped FASTA sequences with clean sequence IDs
- `<prefix>.anno.tsv` — Per-copy ground truth (`chrom, start, end, motif_id, ref_motif, orientation, sequence, cigar, n_sub, n_ins, n_del`) with extended CIGAR (`=/X/I/D`)
- `<prefix>.anno_woMut.tsv` — Per-block ground truth (`chrom, start, end, motif_id, motif, orientation, copyNumber, ref_length, actual_length`)
- `<prefix>.bed` — Standard 0-based half-open BED6 intervals marking each simulated TR locus

## Python API

For programmatic dataset generation in Python, use `simulate_tr` (returns in-memory sequences, blocks, per-copy CIGARs, and aggregate statistics):

```python
from vampire._generator import simulate_tr

res = simulate_tr(
    ["AACGTT", "AACGGT"],
    mode="hor",
    copy_number=100,
    sub_rate=0.04,
    ins_rate=0.01,
    del_rate=0.01,
    indel_ext_prob=0.5,
    ts_tv=2.0,
    flank_left=200,
    flank_right=200,
    num_seqs=10,
    threads=4,
    seed=42,
)
print(res.sequences[0].chrom, len(res.sequences[0].sequence), len(res.sequences[0].copies))
```

Legacy classes `TR_singleMotif(motif, length, mutation_rate, seed)` and `TR_multiMotif(motif_list, length, mutation_rate, seed)` remain available as backward-compatible wrappers over the Rust engine.
