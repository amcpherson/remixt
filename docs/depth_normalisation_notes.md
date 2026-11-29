# Depth normalisation notes

Status: the bin level depth model (GC curve per bin, with a mappability curve or a depth panel of
normals) is in master from `99aa78b`; the mask refactor is `84340cc`. This document records what
motivated it and what was measured along the way, for the WinHER2 WGS samples (isabl project 575,
analyses 607066-607072, GRCh37, bwa-mem2, 151 bp reads, all female).

Working files are outside the repo, under `/data1/shahs3/users/mcphera1/remixt_test/`
(`mapnorm/`, `pon/`, `binbias/`, `amp_windows/`).

## The position level model (removed in `d957e03`)

Effective length was `b_n = sum over fragment lengths f of N(f) sum over positions p of
gc(GC of fragment) * map(p) * map(p + f - 100)`, with `map` the 0/1 indicator that the 100-mer at a
position aligns back with MAPQ >= 1, and the GC curve a lowess of read starts against GC at 10^7
sampled mappable positions. It under-corrected low mappability badly.

Matched normal of 607070, segments >= 10 kb, observed reads / expected from effective length
(`mapnorm/analyse.txt`):

| mappable fraction | median obs/exp |
|---|---|
| < 0.1 | 12.1 |
| 0.1-0.3 | 6.9 |
| 0.3-0.5 | 3.2 |
| 0.5-0.7 | 1.5 |
| 0.95-0.99 | 0.99 |
| > 0.99 | 0.97 |

Correlation of log(obs/exp) with mappable fraction was -0.81. More reads map at MAPQ >= 1 in low
mappability regions than the 100-mer indicator predicts (the reads are 151 bp, and satellite sequence
is under represented in the reference: chr16 46.39-46.50 Mb was 126x while 79% mappable). This is a
normalisation problem, not something a mask fixes. Every normal also kept a negative GC slope after
correction (-0.13 to -0.32 in log obs/exp per unit GC, mappable bins).

## Panel of normals, prototype (leave one out, 7 normals, 10 kb bins)

Fitting the remixt observation model on the normals with copy number fixed at 2, a per bin factor
on top of each normal's own GC and mappability bias (`pon/pon_fit.py`, `pon/loo.py`), and testing on
the held out normal:

| | raw (position model) | with panel factor |
|---|---|---|
| median obs/exp, map < 0.1 | 37x | 0.92 |
| median obs/exp, map 0.1-0.3 | 9.1x | 1.01 |
| median abs log error per normal | 0.033-0.039 | 0.014-0.024 |
| bins outside 0.8-1.25 | 5.0% | 1.2% |
| GC slope (mappable bins) | -0.13 to -0.32 | about 0 for 5 normals, halved for the 2 most GC biased |

This led to the bin level model now in master.

## Things to keep consistent

- **Duplicate filtering.** Production isabl runs use `--filter_duplicates true` (see
  `pipeline_report.html`). Bin counts, panel counts and segment counts must all use the same
  setting. A mismatch made masked counts exceed segment counts and gave negative read counts when the
  mask was applied by subtraction; this is why the mask is now applied when fragments are read
  (`84340cc`), in one place, for segment counts, bin counts and lengths alike.
- **Segment order.** New experiments order segments from chr1; the production experiments of these
  analyses start at chr5. Compare calls between runs by coordinates, never by row.
- The allele counts are not masked. Masked regions are mostly segmental duplications and satellites,
  whose SNP allele counts are also unreliable; masking them too is an open option.

## Depth residual against segment length

Spread (1.4826 MAD) of log(observed / expected) per segment for a panel mode fit of 607070
(non windowed, non outlier segments), converted to an implied negative binomial overdispersion:

| segment length | segments | spread | implied r |
|---|---|---|---|
| 10-20 kb | 23 | 5.6% | 340 |
| 20-50 kb | 51 | 5.0% | 420 |
| 50-100 kb | 65 | 4.8% | 440 |
| 100-200 kb | 137 | 3.7% | 750 |
| 200-500 kb | 2104 | 2.7% | 1440 |
| 500 kb-1 Mb | 3441 | 1.6% | 3860 |

Precision grows with length much more slowly than proportionally: nearly flat below 100 kb, about
length^0.6 above. Most of the residual is segment scale variation (correction residual, integer copy
numbers approximating the depth), not counting noise. A single fitted `negbin_r_0` (about 1500) is
roughly right for 200-500 kb segments, too precise for short ones and not precise enough for long ones.

An overdispersion proportional to length (`negbin_r_0_length_ref`, tried in the `amp-windows-pon`
worktree) fitted `negbin_r_0` = 19-29 per 10 kb and made fits worse (607070 q-window fit selected
ploidy 1.93). Do not use it. If the noise model is revisited, use a fitted power of length or a
floor plus a per bin term, calibrated on normals.

## Open options

1. Calibrate the depth noise model on normals with the panel: per segment variance as a function of
   length, used as a per segment `r` in the total likelihood.
2. Mask allele counts in the panel mask as well.
3. Compare curve and panel modes on more tumours. In 607070 only the panel mode let the ERBB2 core
   reach its depth level (about 91 against a depth of 96-99, versus about 51 in curve mode).
