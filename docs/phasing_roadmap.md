# Phasing and haplotype block roadmap

Status: diagnosis done, no fixes implemented yet.
Diagnostic tool: `scripts/check_phasing_switches.py`.

## Symptom

Some bins have a clonal looking total depth but an intermediate allele ratio,
so they look subclonal in the allele specific signal only. They are either
called with an allele only subclonal state (same total copy number in every
clone, different major/minor split) or absorbed by the allele outlier
component (`prob_is_outlier_allele` close to 1). In both cases `minor_raw` in
the `/cn` table is visibly off from its neighbours.

## Diagnosis (worked example)

Analysis: isabl 607620, GRCh37, IID_H158151 T01 and T02 against N01, remixt
v0.6.2, default phasing settings (shapeit2 with 1000G phase1 v3,
`shapeit_num_samples=100`, `shapeit_confidence_threshold=0.95`).

Bin 3:165,000,000-165,500,000:

| | T01 | T02 |
|---|---|---|
| total reads, this bin vs neighbours | 123.6k vs about 123k | 202.5k vs about 205k |
| minor allele fraction, this bin vs neighbours | 0.25 vs about 0.17 | 0.19 vs about 0.10 |
| `minor_raw` (expected 0) | 0.50 | 0.47 |
| call | 5\|0 / 4\|0, same as neighbours | 4\|0 / 4\|0, same as neighbours |
| `prob_is_outlier_allele` | 1.0 | 1.0 |

The bin has 2 haplotype blocks. Block 6975 (164,963,899-165,231,082,
188 SNPs) holds a clean 0.83 (T01) / 0.90 (T02) haplotype fraction for its
first 137 SNPs, then flips to 0.17 / 0.10 between 165,112,926 and 165,117,883.
The normal is 0.50 throughout, so genotyping is fine. Every other multi SNP
block nearby is clean. Shapeit put the same switch in all 100 samples, so the
changepoint confidence was about 1.0 and the block was never split.

`phase_segments` picks one major allele per block, so the 51 SNPs after the
switch add their major haplotype reads to the minor count.

### How common (chr3, whole chromosome)

From `check_phasing_switches.py --chromosomes 3`:

- 2,167 blocks with at least 8 SNPs, 1,395 in imbalanced regions.
- 58 blocks contain a mirror image switch (p to 1-p, llr above 30), covering
  5.34 Mb of blocks. That is about one hidden switch per 1.5 Mb of imbalanced
  sequence. Switched blocks are the longer ones (median 64 SNPs vs 34).
- The 58 switches fall in 51 bins. About half are absorbed as allele outliers
  (23 in T01, 26 in T02). The rest leave `minor_raw` 0.05-0.18 above an
  expected 0. One became a spurious subclonal call: T02 3:167.5 Mb,
  4|0 / 4|1, a subclonal gain of the minor allele invented to explain the
  allele ratio (two switched blocks, 7021 and 7028; `minor_raw` 0.70).

Genome wide, allele outlier bins cover 5.4% (T01) and 6.9% (T02) of the
genome, and 74-80% of them are in LOH (`minor_raw_e` about 0), where switches
are most visible. Switch counts were only measured on chr3.

Other block statistics for this sample: 2.13M het SNPs, 99,424 blocks, 58% of
blocks are single SNPs (about 2.7% of SNPs), median 20 SNPs and about 24 kb
per multi SNP block.

## Critique of the current pipeline

1. **Block confidence is overconfident.** `infer_haps_grch37_shapeit2`
   builds one haplotype graph with `--no-mcmc`, draws
   `shapeit_num_samples` haplotype pairs from it, and splits blocks where
   fewer than `shapeit_confidence_threshold` of samples agree. That measures
   sampling variance within one graph, not phasing accuracy. A switch encoded
   in the graph appears in all samples, so the threshold cannot catch it.
2. **Old panel and phaser on GRCh37.** shapeit2 with 1000G phase1 v3 (about
   1,092 individuals). The GRCh38 path already uses shapeit4 with the 1000G
   high coverage panel (`infer_haps_grch38_shapeit4`).
3. **Tumour data is never used to check phasing.** In LOH and strong gains the
   tumour shows the phase almost exactly. Battenberg and HATCHet style tools
   use this to correct phasing. Here `count_allele_reads` sums all SNPs of a
   block together, so the switch is lost before the model sees it.
4. **Per block major allele choice is biased in balanced regions.**
   `phase_segments` takes the argmax of each block's own counts, a winner's
   curse that pushes balanced regions toward imbalance. Small here because
   single SNP blocks are only about 2.7% of SNPs, but it grows at low depth
   and with any fix that makes blocks shorter.
5. **The allele outlier component hides the problem.** It keeps most switched
   bins from becoming wrong calls, but discards their allele information, and
   plots of raw major/minor still look subclonal.
6. Minor: `count_allele_reads` keeps one arbitrary SNP per fragment
   (`drop_duplicates('fragment_id')`), so a read spanning two blocks is
   assigned to one at random. Harmless for counts, but worth knowing if
   counting moves to per SNP.

## Roadmap

Ordered by expected payoff.

### 1. Tumour guided block splitting (main fix)

Split haplotype blocks where the tumours show a mirror flip, before
`phase_segments`.

- Count reads per SNP rather than per block (extend `count_allele_reads` to
  keep `position`, or add a per SNP table alongside the block counts).
- Pool evidence across all tumour samples of the analysis. Per block, find the
  best single split by binomial likelihood ratio, accept it if both sides are
  imbalanced and mirror each other (`|p_left + p_right - 1|` small), and
  recurse on each side for multiple switches. `scripts/check_phasing_switches.py`
  implements the single split test (`best_split`, `is_mirror_flip`) and can be
  lifted into `remixt/analysis/haplotype.py`.
- Give split blocks new `hap_label`s and rerun the per segment counting and
  phasing.
- Careful with real subclonal or sample specific allelic changes: require a
  mirror flip (not just a shift in p), and consider requiring agreement across
  samples where more than one is imbalanced.
- Validation: on 607620 chr3 the 58 flagged blocks should be split, allele
  outlier bins in LOH should drop, and the T02 3:167.5 Mb call should become
  4|0 / 4|0. Also check no new splits appear in balanced regions.

### 2. Better phasing for GRCh37

- Move GRCh37 to shapeit4 (or shapeit5) with the 1000G phase 3 panel, reusing
  the GRCh38 code path (`infer_haps_grch38_shapeit4`,
  `calculate_haplotypes`).
- Needs new reference data in `ref/remixt_GRCh37` (phase 3 BCFs, b37 genetic
  maps) and a matching `ref_data.py` step.
- Compare switch counts from `check_phasing_switches.py` before and after on
  the same analysis.

### 3. Stopgaps (no new code paths)

- Raise `shapeit_confidence_threshold` (for example 0.99) or cap block
  length (kb or SNP count). Trades fewer missed switches for more short
  blocks, which worsens item 4 of the critique. Probably only worth it
  together with item 4 below.

### 4. Less biased block phasing

- Replace the per block argmax in `phase_segments` with something that
  shrinks short blocks toward the segment level allele ratio, or phases
  adjacent blocks jointly (an HMM over blocks within a segment, using the
  library with the strongest imbalance as now).
- Lower priority unless blocks get much shorter.

### 5. Reporting

- Add a QC metric per analysis: number of allele outlier bins in LOH, and the
  output of `check_phasing_switches.py` on a few chromosomes.
- In the report and plots, mark bins with high `prob_is_outlier_allele` so
  raw allele signal there is not read as subclonal.

## Running the diagnostic

Needs pandas, numpy, scipy and pytables only. The `remixt` micromamba env
(older remixt) cannot read new seqdata or results; `osteodlp` works.

```
D=/data1/papaemme/isabl/data/analyses/76/20/607620
python scripts/check_phasing_switches.py \
    --haplotypes $D/raw_data/haplotypes.tsv \
    --seqdata $D/raw_data/seqdata/sample_IID_H158151_T01_01_WG01.h5 \
              $D/raw_data/seqdata/sample_IID_H158151_T02_01_WG01.h5 \
    --chromosomes 3 \
    --results $D/IID_H158151_T01_01_WG01.h5 $D/IID_H158151_T02_01_WG01.h5 \
    --output switches_chr3.tsv
```

About 70 s for chr3 with two tumours. `--region 160000000-171000000` reads only
that window (seconds). `--snp-output` writes the per SNP phased counts for
plotting a block.
