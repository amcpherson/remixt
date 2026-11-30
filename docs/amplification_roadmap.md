# High level amplification roadmap

Status: diagnosis done, prototypes on branch `amp-windows-pon`, nothing merged.
Worked example: isabl 607070 (IID_H214967 T01 against N01, WinHER2, GRCh37), ERBB2 amplicon at
chr17 37.5-38.3 Mb and the 17q21 amplicon at 46.8-48.5 Mb. Depth correction is the bin level model
with a depth panel of normals (see `depth_normalisation_notes.md`), leaving out the tumour's own normal.

## Symptom

High level amplicons are called far below their depth (ERBB2 core at 3-5 copies in production
where depth implies about 96), the flanks of amplicons are smoothed to one level, and the cost of
amplicon edges pulls the ploidy selection towards low ploidy solutions.

## What we learned

### 1. Transitions at amplicon edges dominate the ELBO

The transition penalty is 10 per copy changed, per clone, plus an allele term. With the position
level depth model and depth centred windows, 607070 selected ploidy 1.96 and the ELBO favoured low
ploidy by 18,680 (5,084 with transitions saturated at 5 copies). A single junction at chr16 46.5 Mb
cost 3,380. Saturation (`transition_saturation`, `transition_model = 2`) caps a junction at
100 = 5 copies x 2 clones x 10 (x 2 with the allele term), which is still large next to the depth
evidence of one segment (point 4).

### 2. Windows for high copy number segments

`amp_windows` replaces the masked depth of high copy number segments with a window of states
(+-3 major, +-2 minor) around a centre. Depth centred windows cannot reach levels that only make
sense jointly with their neighbours (a short fold-back segment at half the amplicon level).
q-guided recentring (`amp_window_recenter='q'`) scores clonal candidates on a broad grid by likelihood
plus the expected transition potentials to the neighbours' current marginals and breakpoint
posteriors, and moves windows over several sweeps with ELBO acceptance. It resolved the ERBB2 fold-back
in tests, but all its moves are one segment at a time with breakpoint copy numbers held fixed.

### 3. Repeats are a normalisation problem

Low mappability regions get more reads than the position level model expected; fixed by the bin
level model with a depth panel, not by masking. See `depth_normalisation_notes.md`.

### 4. The outlier component caps the depth evidence of any segment

The total read count is a two part negative binomial mixture (inlier `negbin_r_0`, outlier
`negbin_r_1` about 7, prior 0.01). Because the outlier part is so broad, labelling a segment an
outlier costs about -log(0.01) whatever its depth, so a long, deeply covered segment's depth is worth
only about 7-8 log units against up to 100 per capped junction. For 607070 (panel, q-windows, cap 5):

| segment (chr17) | reads | call / depth | loss as inlier | loss with outlier allowed |
|---|---|---|---|---|
| 38.11-38.25 Mb | 371,260 | 1.37 | 64 | 7.6 |
| 38.09-38.11 Mb | 102,868 | 0.84 | 23 | 7.3 |
| 48.0-48.5 Mb | 1,716,003 | 1.15 | 14 | 7.3 |

16% of windowed segments were labelled outliers (14% of their reads), against 2.3% elsewhere.
Bounding `negbin_r_1` from below does not help: at r = 50 a 40% depth miss still costs only about 7.

An outlier prior that falls with segment length, `log pi_n = max(1, l_n / 10 kb) * log pi_0` (the
probability that every 10 kb stretch of the segment is aberrant), closes this escape: the 140 kb
flank segment's outlier log prior goes from -4.6 to -61. A prior on read count was rejected because
read count is data, and it would protect amplified segments most.

### 5. The inlier overdispersion also caps precision, and does not scale with length

A single `negbin_r_0` (about 1,500) limits a segment's depth precision to about 2.6%. Measured residuals
do not average out linearly with length (table in `depth_normalisation_notes.md`), and an
overdispersion proportional to length fitted `negbin_r_0` = 19-29 per 10 kb and made fits worse.

### 6. Amplicon edges are dense clusters of fold-back breakpoints

At ERBB2 the steps sit on fold-backs (same strand ends a few hundred bp to 8 kb apart around a short
segment) and a small inversion: breakpoints 42, 43, 45, 46, 47, 48, 49 (diagram:
`/data1/shahs3/users/mcphera1/remixt_test/amp_windows/erbb2_block.png`). A fold-back with copy number
b lowers the copy number by b at both of its junctions, so a step of 2b across the short segment can
cost nothing. 17q21 (breakpoints 53-65) is the same kind of cluster. The fit decodes them all at
1-5 copies. Breakpoint states go up to 118 copies, so the state space is not the limit.

### 7. Within the current likelihood the model prefers to ignore depth; with point 4 fixed it follows depth

`block_opt.py` optimises segment and breakpoint copy numbers jointly over the ERBB2 block
(segments 5118-5135, 7 free breakpoints): exact Viterbi over a broad clonal grid for fixed breakpoint
copy numbers, alternating with a grid search over each breakpoint. Energies relative to the decoded
panel q-window fit (init 26):

| depth likelihood | decoded fit | block optimum | optimum's ERBB2 core | optimum's 38.11-38.25 Mb (depth 38) |
|---|---|---|---|---|
| as fitted (outlier prior 0.01) | -481 | -253 | 61-65 (depth 96-105) | 5 |
| outlier prior by length | -541 | -217 | 95-97 | 36, fold-back 49 at 18 |
| no outlier component | -548 | -232 | 97-99 | 37, fold-back 49 at 19 |

With the outlier escape closed the optimum follows depth through the whole block and pays only
-40 in transitions (against -320 decoded), using fold-back 45 at 25 copies and 49 at 18-19. It is
about 320 better than the decoded fit, which the one segment at a time window search cannot reach.
So two changes are needed together: close the outlier escape, and search jointly over clusters of
short segments and their breakpoints. Remaining misses in the optimum: 38.09-38.11 Mb (depth 62)
at 45-49, and the 7 kb segment at 38.255 Mb (depth 2, too short for the likelihood) at 18.

### 8. Clonal transitions are charged once per clone

`calculate_log_transmat` sums `-penalty * calc_transition(delta_m)` over clones, so a clonal change
of d copies costs twice as much as the same change in one clone. A capped clonal amplicon edge costs
100, half of which is this double counting. It also makes subclonal explanations relatively cheap,
which may be related to the selected fits with about 40% of the genome divergent between clones.

## Results across the WinHER2 tumours (panel mode, 10 kb bins)

| tumour | production ploidy | baseline ploidy | q-window ploidy | same calls as production, base / q | ERBB2 depth: base / q-window call |
|---|---|---|---|---|---|
| H158151 T01 | 2.29 | 4.54 (31% div) | 2.29 | 0.2% / 93.7% | 6: 3+2 / 2+1 |
| H158151 T02 | 4.80 | 4.64 | 4.64 | 54% / 52% | 6: 3+2 / 3+2 |
| H214964 | 5.30 | 5.59 | 2.91 | 51% / 0.4% | 109: 5+0 / 46+2 |
| H214965 | 4.28 | 4.26 | 4.46 | 76% / 76% | 28: 5+0 / 20+4 |
| H214966 | 3.08 | 3.20 (39% div) | 3.20 (39% div) | 58% / 58% | 55: 4+0 / 37+14 |
| H214967 (607070) | 3.65 | 3.92 (41% div) | 3.76 | 49% / 79% | 99: 4+0 / 91+4 |
| H214968 | 3.66 | 3.47 | 3.55 | 53% / 52% | 13: 4+2 / 6+3 |
| H214969 | 2.67 | 2.83 | 2.70 | 57% / 67% | 9: 2+0 / 4+0 |

q-windows lift amplicons well above the baseline in every amplified tumour, mostly still short of
depth, and windowed segments are often outliers (18-75 per tumour). H214964 is the opposite failure
to 607070: with q-windows it flips to ploidy 2.91 (ahead by 391). Agreement with production is
expected to be partial because production used the position level depth model.

## Code state

- Branch `amp-windows-pon` (worktree `repos/remixt-pon`), commit `079faef`, on top of the mask
  refactor: amp windows (`amp_windows`, `amp_window_start_iter`, radii), q-guided recentring
  (`amp_window_recenter='q'`, `amp_window_sweeps`), outlier indicators summed out under their priors
  in candidate scoring and refreshed after window rebuilds, `negbin_r_1_min` (default 1, no effect),
  and `pipeline.fit` pass through. It predates v0.6.1-v0.6.3 and needs a rebase.
- Uncommitted in that worktree (diff saved at
  `/data1/shahs3/users/mcphera1/remixt_test/amp_windows/length_scaling_uncommitted.diff`):
  per segment `negbin_r_0_scale` and `outlier_total_prior_exponent` in `bpmodel.pyx`, with
  `negbin_r_0_length_ref` and `outlier_prior_length_ref` options. Keep the outlier prior, drop the
  overdispersion scaling.
- Branch `amp-windows` (worktree `repos/remixt-amp`) is superseded by `amp-windows-pon`.

Diagnostic scripts in `/data1/shahs3/users/mcphera1/remixt_test/amp_windows/`: `run_fit.py` and
`fit_array_exp_pon.sbatch` (one fit per init), `compare.py` (against production, by coordinates),
`summarise_fit.py`, `summarise_tumours.py`, `decompose.py` (exact energy split into likelihood, prior
and per junction transitions), `region_table.py`, `brk_ends.py` (breakpoint ends and calls),
`config_energy.py` (energy of hand edited configurations), `block_opt.py` (joint block optimum),
`draw_block.py` (diagram), `resid_vs_length.py`. Experiments in both depth modes for all 8 tumours are
under `remixt_test/binbias/tumours/`.

## Options to move forward

In the order I would try them.

1. **Outlier prior by segment length.** Keep `outlier_prior_length_ref` (10 kb), drop the
   overdispersion scaling, rebase onto master. Cheap; needed for anything below to follow depth.
2. **Block proposals in the windowed fit.** Around clusters of short segments joined by breakpoints
   (amplicon edges), optimise segment and breakpoint copy numbers jointly as `block_opt.py` does, rebuild
   windows around the result and accept on ELBO. Test on 607070 and H214964 (opposite ploidy failures),
   then all 8.
3. **Charge clonal changes once.** A new `transition_model` with a star tree parsimony cost per
   junction, `min over c of f(c) + sum_m f(d_m - c)` with `f(x) = min(|x|, cap)` and `d_m` the clone
   change after the breakpoint term: clonal (d, d) costs f(d), one clone (0, k) costs f(k), (5, 3)
   costs 5 instead of 8. Needs joint (not per clone) versions of the breakpoint expectation in
   `calculate_log_transmat`, of `update_p_breakpoint`, and of the window proposal's junction scoring.
   Halves the cost of clonal amplicon edges, makes subclonal explanations relatively dearer, and may
   need the base penalty recalibrated. Open question: should a one clone change carry an extra cost,
   given the existing divergence prior?
4. **A breakpoint free transition model.** Transitions as a mixture in probability space:
   stay with 1 - rho_n, a narrow local kernel (one allele or one clone, by a relative step) with
   rho_n * alpha, and a jump to any state from a broad prior with rho_n * (1 - alpha), with rho_n from
   genomic distance or a per bin rate. Large steps then cost about the same as small ones (about
   -log rho, 8-12 like change point methods), which is what amplicon edges need. An optional state
   extension (current, background) with a cheap return to background models amplicon exits. The
   stay plus jump part is identity plus rank one, so forward-backward is O(S) per junction (the
   Li-Stephens haplotype copying trick: Li and Stephens 2003, Genetics 165:2213; also fastPHASE),
   and `bpmodel.sum_product_2paramtrans` already implements that recursion; a sparse local kernel adds
   O(S k). That would make full state spaces to about 150 copies tractable without windows, and
   breakpoints become optional evidence (raise rho or make the jump free at a breakpoint). The current
   per clone log penalties are not low rank, so this is a rewrite of the transition model, and it needs
   a calibrated depth noise model (option 1 of the normalisation notes) to avoid over segmentation.
5. **Short segments.** Segments under the 10 kb likelihood length enter only through transitions
   (the 7 kb segment at 38.255 Mb, depth 2, called 18 in the block optimum). Consider including
   short segments with enough reads, with a noise model that reflects their length.
6. **Selection.** Look at why baseline fits with about 40% of the genome divergent between clones win
   (H158151 T01, H214966, 607070), and at H214964's q-window ploidy flip, after options 1-3.
