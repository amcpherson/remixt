"""Find phasing switch errors inside "confident" haplotype blocks.

ReMixT sums allele read counts per haplotype block (count_allele_reads) and
picks a major allele per block (phase_segments).  If shapeit has an
undetected switch inside a block, the SNPs after the switch contribute their
major haplotype reads to the minor count.  The resulting bin keeps a clonal
total depth but an intermediate allele ratio, so it looks subclonal in the
allele specific signal only (or is absorbed by the allele outlier component).

In regions of strong allelic imbalance (LOH, high level gains) the tumour
itself reveals the phase: every SNP of a correctly phased block should show
the same haplotype fraction p, and a switch shows as a mirror flip p -> 1-p.
For each block this script fits the best single split point by binomial
likelihood ratio and flags mirror flips.

Inputs are files from a remixt output directory:
  raw_data/haplotypes.tsv
  raw_data/seqdata/sample_<tumour>.h5   (one or more tumours)
  <tumour>.h5                            (optional results, for --results)

Usage:
  python check_phasing_switches.py \\
      --haplotypes raw_data/haplotypes.tsv \\
      --seqdata raw_data/seqdata/sample_T01.h5 raw_data/seqdata/sample_T02.h5 \\
      --chromosomes 3 [--region 160000000-171000000] \\
      [--results T01.h5 T02.h5] \\
      --output switches.tsv [--snp-output snps.tsv]

Needs pandas, numpy, scipy and pytables only (no remixt import), so it runs in
any environment that can open the HDF5 files.  The seqdata allele tables are
read directly with pytables because older remixt installs cannot read seqdata
written by current code.

Output (one row per flagged block):
  chromosome, hap_label, n_snps, start, end : the block
  switch_pos            : first SNP after the best split (best scoring sample)
  switch_prev_pos       : last SNP before the split; the switch lies between
  <sample>_p_left/_p_right : fraction of reads on hap allele_id 0 either side
  <sample>_llr          : log likelihood ratio of split vs no split
  with --results, per results file: the containing /cn segment, its
  prob_is_outlier_allele, minor_raw, minor_raw_e, whether the clones differ
  (subclonal) and whether they differ with equal total copy number
  (allele_only_subclonal, the typical symptom of a missed switch).

A summary per chromosome is printed to stderr.  Detection power is limited to
imbalanced regions; switches in balanced regions are invisible (and harmless
for the allele ratio).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import scipy.special
import tables


def sample_label(path):
    name = os.path.basename(path)
    for suffix in ('.h5', '.hdf5'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    if name.startswith('sample_'):
        name = name[len('sample_'):]
    return name


def allele_columns(table):
    """Column order of the seqdata allele table values block."""
    try:
        for axis, cols in table.attrs.non_index_axes:
            if axis == 1:
                return list(cols)
    except AttributeError:
        pass
    return ['fragment_id', 'position', 'is_alt']


def row_bound(table, pos_idx, position):
    """First row with position >= given position (table sorted by position)."""
    lo, hi = 0, table.nrows
    while lo < hi:
        mid = (lo + hi) // 2
        if table.read(mid, mid + 1)['values_block_0'][0, pos_idx] < position:
            lo = mid + 1
        else:
            hi = mid
    return lo


def read_snp_counts(seqdata_filename, chromosome, start=None, end=None, chunk_rows=20_000_000):
    """Ref and total read counts per SNP position from a seqdata file."""
    with tables.open_file(seqdata_filename) as f:
        node = f'/alleles/chromosome_{chromosome}/table'
        if node not in f:
            return pd.DataFrame(columns=['alt_count', 'total_count'], dtype=int)
        table = f.get_node(node)
        cols = allele_columns(table)
        pos_idx, alt_idx = cols.index('position'), cols.index('is_alt')

        row_lo = 0 if start is None else row_bound(table, pos_idx, start)
        row_hi = table.nrows if end is None else row_bound(table, pos_idx, end + 1)

        positions, alt, total = [], [], []
        last_pos = -1
        for i in range(row_lo, row_hi, chunk_rows):
            v = table.read(i, min(row_hi, i + chunk_rows))['values_block_0']
            pos = v[:, pos_idx]
            if pos[0] < last_pos or np.any(np.diff(pos) < 0):
                raise ValueError(f'{seqdata_filename} chromosome {chromosome} alleles not sorted by position')
            last_pos = pos[-1]
            uniq, inv = np.unique(pos, return_inverse=True)
            positions.append(uniq)
            alt.append(np.bincount(inv, weights=v[:, alt_idx], minlength=len(uniq)))
            total.append(np.bincount(inv, minlength=len(uniq)))

    if not positions:
        return pd.DataFrame(columns=['alt_count', 'total_count'], dtype=int)

    counts = pd.DataFrame({
        'position': np.concatenate(positions),
        'alt_count': np.concatenate(alt).astype(int),
        'total_count': np.concatenate(total).astype(int),
    })
    # Positions split across chunk boundaries
    return counts.groupby('position').sum()


def binom_ll(k, n):
    p = np.where(n > 0, k / np.maximum(n, 1), 0.5)
    return scipy.special.xlogy(k, p) + scipy.special.xlogy(n - k, 1 - p)


def best_split(k, n, min_flank):
    """Best single split of a block by binomial likelihood ratio.

    Returns (llr, split_index) where split_index is the first SNP of the right
    side, or (0, None) if the block is too short.
    """
    m = len(k)
    if m < 2 * min_flank:
        return 0.0, None
    kc, nc = np.cumsum(k), np.cumsum(n)
    K, N = kc[-1], nc[-1]
    idx = np.arange(min_flank, m - min_flank + 1)
    left_k, left_n = kc[idx - 1], nc[idx - 1]
    llr = binom_ll(left_k, left_n) + binom_ll(K - left_k, N - left_n) - binom_ll(K, N)
    j = int(np.argmax(llr))
    return float(llr[j]), int(idx[j])


def is_mirror_flip(p1, p2, min_dev, mirror_tol):
    return (
        (p1 - 0.5) * (p2 - 0.5) < 0
        and abs(p1 - 0.5) > min_dev
        and abs(p2 - 0.5) > min_dev
        and abs(p1 + p2 - 1) < mirror_tol
    )


def scan_chromosome(haps, labels, args):
    """Scan blocks of one chromosome; returns (flagged rows, summary dict)."""
    rows = []
    n_tested = n_imbalanced = 0
    for hap_label, block in haps.groupby('hap_label', sort=False):
        if len(block) < args.min_snps:
            continue
        n_tested += 1
        per_sample = {}
        for s in labels:
            k = block[f'{s}_h0'].values.astype(float)
            n = block[f'{s}_tot'].values.astype(float)
            per_sample[s] = (k, n)

        # Choose the split from the sample with the strongest evidence
        best = (0.0, None, None)
        imbalanced = False
        for s, (k, n) in per_sample.items():
            if n.sum() > 0 and abs(k.sum() / n.sum() - 0.5) > args.min_dev:
                imbalanced = True
            llr, i = best_split(k, n, args.min_flank)
            if i is not None and llr > best[0]:
                best = (llr, i, s)
        llr, i, s_best = best
        if i is None:
            continue

        row = {
            'chromosome': block['chromosome'].iloc[0],
            'hap_label': hap_label,
            'n_snps': len(block),
            'start': block['position'].iloc[0],
            'end': block['position'].iloc[-1],
            'switch_prev_pos': block['position'].iloc[i - 1],
            'switch_pos': block['position'].iloc[i],
            'best_sample': s_best,
        }
        flagged = False
        for s, (k, n) in per_sample.items():
            nl, nr = n[:i].sum(), n[i:].sum()
            p1 = k[:i].sum() / nl if nl > 0 else np.nan
            p2 = k[i:].sum() / nr if nr > 0 else np.nan
            s_llr = float(binom_ll(k[:i].sum(), nl) + binom_ll(k[i:].sum(), nr) - binom_ll(k.sum(), n.sum()))
            row[f'{s}_p_left'] = p1
            row[f'{s}_p_right'] = p2
            row[f'{s}_llr'] = s_llr
            if abs(p1 - 0.5) > args.min_dev or abs(p2 - 0.5) > args.min_dev:
                imbalanced = True
            if s_llr > args.min_llr and is_mirror_flip(p1, p2, args.min_dev, args.mirror_tol):
                flagged = True
        n_imbalanced += imbalanced
        if flagged:
            rows.append(row)

    return rows, {'blocks_tested': n_tested, 'blocks_imbalanced': n_imbalanced, 'blocks_switched': len(rows)}


def annotate_results(switches, results_filenames):
    for filename in results_filenames:
        label = sample_label(filename)
        cn = pd.read_hdf(filename, '/cn')
        cn['chromosome'] = cn['chromosome'].astype(str)
        ann = []
        for _, r in switches.iterrows():
            seg = cn[(cn['chromosome'] == str(r['chromosome'])) & (cn['start'] <= r['switch_pos']) & (cn['end'] > r['switch_pos'])]
            if len(seg) == 0:
                ann.append({})
                continue
            seg = seg.iloc[0]
            clone_cols = sorted(c for c in cn.columns if c.startswith('major_') and c[6:].isdigit() and c != 'major_0')
            clone_states = set((seg[c], seg['minor_' + c[6:]]) for c in clone_cols)
            subclonal = len(clone_states) > 1
            allele_only_subclonal = subclonal and len(set(a + b for a, b in clone_states)) == 1
            ann.append({
                f'{label}_seg_start': seg['start'],
                f'{label}_seg_end': seg['end'],
                f'{label}_prob_is_outlier_allele': seg.get('prob_is_outlier_allele', np.nan),
                f'{label}_minor_raw': seg.get('minor_raw', np.nan),
                f'{label}_minor_raw_e': seg.get('minor_raw_e', np.nan),
                f'{label}_subclonal': int(subclonal),
                f'{label}_allele_only_subclonal': int(allele_only_subclonal),
            })
        switches = pd.concat([switches.reset_index(drop=True), pd.DataFrame(ann)], axis=1)
    return switches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--haplotypes', required=True, help='remixt raw_data/haplotypes.tsv')
    parser.add_argument('--seqdata', nargs='+', required=True, help='tumour seqdata h5 files')
    parser.add_argument('--chromosomes', nargs='+', required=True)
    parser.add_argument('--region', help='start-end, only with a single chromosome')
    parser.add_argument('--results', nargs='*', default=[], help='remixt results h5 files to annotate')
    parser.add_argument('--output', required=True, help='flagged switches TSV')
    parser.add_argument('--snp-output', help='optional per SNP phased counts TSV')
    parser.add_argument('--min-snps', type=int, default=8, help='minimum SNPs in a block to test')
    parser.add_argument('--min-flank', type=int, default=3, help='minimum SNPs either side of a split')
    parser.add_argument('--min-llr', type=float, default=30.0)
    parser.add_argument('--min-dev', type=float, default=0.2, help='min |p - 0.5| on both sides of a flip')
    parser.add_argument('--mirror-tol', type=float, default=0.15, help='max |p_left + p_right - 1|')
    args = parser.parse_args()

    start = end = None
    if args.region:
        if len(args.chromosomes) != 1:
            parser.error('--region requires a single chromosome')
        start, end = (int(float(x)) for x in args.region.split('-'))

    haps_all = pd.read_csv(args.haplotypes, sep='\t', dtype={'chromosome': str})
    haps_all = haps_all[haps_all['allele_id'] == 0]
    labels = [sample_label(f) for f in args.seqdata]

    all_rows, all_snps = [], []
    for chromosome in args.chromosomes:
        haps = haps_all[haps_all['chromosome'] == str(chromosome)]
        if start is not None:
            haps = haps[(haps['position'] >= start) & (haps['position'] <= end)]
        haps = haps.sort_values('position').set_index('position')[['chromosome', 'allele', 'hap_label']]

        for label, filename in zip(labels, args.seqdata):
            counts = read_snp_counts(filename, chromosome, start, end)
            haps = haps.join(counts.rename(columns={'alt_count': f'{label}_alt', 'total_count': f'{label}_tot'}), how='left')
            haps[[f'{label}_alt', f'{label}_tot']] = haps[[f'{label}_alt', f'{label}_tot']].fillna(0).astype(int)
            # Reads supporting haplotype allele_id 0
            haps[f'{label}_h0'] = np.where(haps['allele'] == 1, haps[f'{label}_alt'], haps[f'{label}_tot'] - haps[f'{label}_alt'])
        haps = haps.reset_index()

        rows, summary = scan_chromosome(haps, labels, args)
        all_rows.extend(rows)
        if args.snp_output:
            all_snps.append(haps)

        span = sum(r['end'] - r['start'] for r in rows) / 1e6
        print(f'chromosome {chromosome}: hets {len(haps)}, blocks>={args.min_snps} SNPs {summary["blocks_tested"]}, '
              f'imbalanced {summary["blocks_imbalanced"]}, with mirror switch {summary["blocks_switched"]} '
              f'({span:.2f} Mb of blocks)', file=sys.stderr)

    switches = pd.DataFrame(all_rows)
    if len(switches) and args.results:
        switches = annotate_results(switches, args.results)
    switches.to_csv(args.output, sep='\t', index=False, float_format='%.4g')

    if args.snp_output:
        pd.concat(all_snps, ignore_index=True).to_csv(args.snp_output, sep='\t', index=False)


if __name__ == '__main__':
    main()
