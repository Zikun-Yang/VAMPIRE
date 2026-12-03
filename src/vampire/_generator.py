from typing import Any
import numpy as np
import polars as pl
import logging

logger = logging.getLogger(__name__)

def run_generator(cfg: dict[str, Any]) -> None:
    '''
    Generate simulated tandem repeat sequences

    Parameters
    ----------
        motifs: list[str]
            List of motifs to generate
        length: int
            Length of the tandem repeat
        mutation_rate: float
            Mutation rate, 0 - 1
        seed: int
            Random seed
        prefix: str
            Prefix for the output files

    Returns
    -------
        None
    
    Generates the following files:
        - <prefix>.fa # sequence file
        - <prefix>.anno.tsv # annotation file with actual sequence
        - <prefix>.anno_woMut.tsv # annotation file without mutations
    '''

    motif_list_len = len(cfg['motifs'])
    # normalize case first: lowercase motifs are valid input and are simply
    # uppercased instead of being rejected
    motifs = [motif.upper() for motif in cfg['motifs']]

    # check invalid characters
    for motif in motifs:
        if not motif or not all(c in 'ACGT' for c in motif):
            raise ValueError("ERROR: Invalid characters in motif!")

    if motif_list_len == 1:
        tr = TR_singleMotif(motifs[0], cfg['length'], cfg['mutation_rate'], cfg['seed'])
    else:
        tr = TR_multiMotif(motifs, cfg['length'], cfg['mutation_rate'], cfg['seed'])

    tr.save_seq_and_anno(cfg['prefix'])

def mutate(motif: str, mutation_df: pl.DataFrame) -> str:
    """
    Apply mutations INSIDE a single motif (local coordinate system)
    """
    let2num = {'A': 0, 'G': 1, 'C': 2, 'T': 3}
    num2let = {0: 'A', 1: 'G', 2: 'C', 3: 'T'}

    motif_list = list(motif)

    offset = 0  # compensate the position change caused by indel

    for row in mutation_df.iter_rows(named=True):
        pos: int = int(row["position"]) + offset
        typ: str = str(row["type"])
        sft: int = int(row["shift"])

        if typ == 'ins':
            if 0 <= pos <= len(motif_list):
                motif_list.insert(pos, num2let[sft])
                offset += 1

        elif typ == 'del':
            if 0 <= pos < len(motif_list) and len(motif_list) > 1:
                del motif_list[pos]
                offset -= 1

        elif typ == 'sub':
            if 0 <= pos < len(motif_list):
                if sft == 0:
                    sft = np.random.randint(1, 4)
                motif_list[pos] = num2let[(let2num[motif_list[pos]] + sft) % 4]

    return "".join(motif_list)


class TR_singleMotif:
    def __init__(self, motif, length, mutation_rate, seed):
        motif = motif.upper()
        if not motif:
            raise ValueError("motif must not be empty")
        self.motif = motif
        self.length = length
        self.mutation_rate = mutation_rate
        self.seed = seed
        logger.debug(f"Initialized with motif: {motif}, length: {length}, mutation_rate: {mutation_rate}, seed: {seed}")
        self.sequence, self.annotation, self.annotation_woMut = self.generate_seq()
        self.validate_annotation()

    def build_mutation_table(self) -> pl.DataFrame:
        """Draw the mutation table in *reference* coordinates (0 .. length)."""
        mutation_num = int(self.mutation_rate * self.length)

        if mutation_num > 0:
            mutation_types = np.array(['sub', 'ins', 'del'])
            positions = np.random.randint(0, self.length, size=mutation_num)
            types = np.random.choice(mutation_types, size=mutation_num)
            shifts = np.random.randint(0, 4, size=mutation_num)

            order = np.argsort(positions)
            positions = positions[order]
            types = types[order]
            shifts = shifts[order]

            return pl.DataFrame({
                'position': positions.tolist(),
                'type': types.tolist(),
                'shift': shifts.tolist()
            })
        return pl.DataFrame({
            'position': pl.Series([], dtype=pl.Int64),
            'type': pl.Series([], dtype=pl.Utf8),
            'shift': pl.Series([], dtype=pl.Int64)
        })

    def generate_seq(self):
        np.random.seed(self.seed)
        motif = self.motif
        motif_len = len(motif)

        # generate mutation table
        mutation_df = self.build_mutation_table()

        annotation = []
        seq_parts = []
        # Two independent cursors:
        #   ref_cur -> position in the *reference* template, drives which
        #              mutations belong to this copy (mutation coordinates are
        #              reference coordinates, so they must never be looked up
        #              with an indel-shifted cursor)
        #   seq_pos -> position in the emitted sequence, used for annotation
        #              coordinates and for charging bases against self.length
        ref_cur = 0
        seq_pos = 0
        copy_count = 1

        def _emit(motif_seq: str) -> None:
            nonlocal seq_pos, copy_count
            remaining = self.length - seq_pos
            if remaining <= 0:
                return
            if len(motif_seq) > remaining:
                motif_seq = motif_seq[:remaining]
            if not motif_seq:
                return
            seq_parts.append(motif_seq)
            annotation.append((seq_pos, seq_pos + len(motif_seq), motif_seq, 1))
            logger.debug(
                f"copy {copy_count}, coordinates: {seq_pos}-{seq_pos + len(motif_seq)}, "
                f"reference offset: {ref_cur}, motif: {motif_seq}"
            )
            seq_pos += len(motif_seq)
            copy_count += 1

        while ref_cur < self.length:
            ref_end = min(ref_cur + motif_len, self.length)
            mut_mask = (mutation_df['position'] >= ref_cur) & (mutation_df['position'] < ref_end)
            mut_tmp = mutation_df.filter(mut_mask)

            # adjust mutation coordinates to motif local
            mut_tmp = mut_tmp.with_columns([
                (pl.col('position') - ref_cur).alias('position')
            ])

            motif_seq = mutate(motif[:ref_end - ref_cur], mut_tmp)
            _emit(motif_seq)
            ref_cur = ref_end

        # net deletions can leave the emitted sequence short of self.length;
        # pad with unmutated template copies so the length contract still holds
        while seq_pos < self.length:
            _emit(motif[: self.length - seq_pos])

        # concatenate complete sequence
        seq = ''.join(seq_parts)
        annotation_df = pl.DataFrame(
            annotation,
            schema=["start", "end", "motif", "rep"],
            orient='row'
        )
        annotation_woMut_df = pl.DataFrame({
            'start': pl.Series([0], dtype=pl.Int64),
            'end': pl.Series([self.length], dtype=pl.Int64),
            'motif': pl.Series([motif], dtype=pl.Utf8),
            'rep': pl.Series([self.length / motif_len], dtype=pl.Float32)
        })

        return seq, annotation_df, annotation_woMut_df

    def validate_annotation(self):
        for row in self.annotation.rows():
            s, e, motif, _ = row
            seq_slice = self.sequence[int(s):int(e)]
            assert seq_slice == motif, f"Annotation mismatch {s}-{e}: {seq_slice} != {motif}"
        assert len(self.sequence) == self.length, f"Sequence length {len(self.sequence)} != {self.length}"

    def save_seq_and_anno(self, prefix):
        width = 60
        with open(prefix+'.fa','w') as f:
            f.write('>'+prefix+'\n')
            for i in range(0,len(self.sequence),width):
                f.write(self.sequence[i:i+width]+'\n')
        self.annotation.write_csv(prefix+'.anno.tsv', separator='\t', include_header=True)
        self.annotation_woMut.write_csv(prefix+'.anno_woMut.tsv', separator='\t', include_header=True)


class TR_multiMotif:
    def __init__(self, motif_list, length, mutation_rate, seed):
        motifs = [motif.upper() for motif in motif_list]
        if not motifs or not all(motifs):
            raise ValueError("motif list must not be empty")
        self.motif_list = motifs
        self.length = length
        self.mutation_rate = mutation_rate
        self.seed = seed
        
        self.sequence, self.annotation, self.annotation_woMut = self.generate_seq()
        self.validate_annotation()

    def generate_seq(self):
        logger = logging.getLogger(__name__)
        np.random.seed(self.seed)

        seq = ''
        annotation_df = pl.DataFrame({
            'start': pl.Series([], dtype=pl.Int64),
            'end': pl.Series([], dtype=pl.Int64),
            'motif': pl.Series([], dtype=pl.Utf8),
            'rep': pl.Series([], dtype=pl.Int64)
        })
        annotation_woMut_df = pl.DataFrame({
            'start': pl.Series([], dtype=pl.Int64),
            'end': pl.Series([], dtype=pl.Int64),
            'motif': pl.Series([], dtype=pl.Utf8),
            'rep': pl.Series([], dtype=pl.Float32)
        })

        l = self.length
        motif_repeats = np.random.randint(1,4, size=len(self.motif_list))
        repeated_motifs = []
        for motif, repeat in zip(self.motif_list, motif_repeats):
            repeated_motifs.extend([motif]*repeat)
        np.random.shuffle(repeated_motifs)

        num_motifs = len(repeated_motifs)
        random_numbers = np.random.dirichlet(np.ones(num_motifs), size=1)[0]
        sublen = (random_numbers*l).astype(int)
        sublen[-1] = l - sum(sublen[:-1])

        cur = 0
        for i in range(len(repeated_motifs)):
            sub_length = int(min(sublen[i], l))
            l -= sub_length
            if sub_length <= 0:
                continue
            logger.debug(f"Generating subTR {i} with consensus motif: {repeated_motifs[i]}, length: {sub_length}")
            # derive an independent seed per sub-TR; reusing self.seed made every
            # sub-TR receive the exact same mutation pattern
            subTR = TR_singleMotif(repeated_motifs[i], sub_length, self.mutation_rate, self.seed + i)
            seq += subTR.sequence
            sub_anno = subTR.annotation.with_columns([
                (pl.col("start")+cur).alias("start"),
                (pl.col("end")+cur).alias("end")
            ])
            sub_anno_woMut = subTR.annotation_woMut.with_columns([
                (pl.col("start")+cur).alias("start"),
                (pl.col("end")+cur).alias("end")
            ])
            annotation_df = pl.concat([annotation_df, sub_anno])
            annotation_woMut_df = pl.concat([annotation_woMut_df, sub_anno_woMut])
            cur += sub_length

        return seq, annotation_df, annotation_woMut_df

    def validate_annotation(self):
        for row in self.annotation.rows():
            s, e, motif, _ = row
            seq_slice = self.sequence[int(s):int(e)]
            assert seq_slice == motif, f"Annotation mismatch {s}-{e}: {seq_slice} != {motif}"
        assert len(self.sequence) == self.length, f"Sequence length {len(self.sequence)} != {self.length}"

    def save_seq_and_anno(self, prefix):
        width = 60
        with open(prefix+'.fa','w') as f:
            f.write(f">{prefix}\n")
            for i in range(0,len(self.sequence),width):
                f.write(f"{self.sequence[i:i+width]}\n")
        self.annotation.write_csv(prefix+'.anno.tsv', separator='\t', include_header=True)
        self.annotation_woMut.write_csv(prefix+'.anno_woMut.tsv', separator='\t', include_header=True)