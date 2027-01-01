# Changelog

All notable changes to ReMixT are listed here, newest first.  Versions are
git tags `vX.Y.Z`, and each has a matching container image
`quay.io/andrew_mcpherson/remixt:vX.Y.Z`.

## [Unreleased]

### Added

- The solutions shown in the HTML report can be filtered by divergence weight.
  The filter applies to the solutions plot, the table of all solutions and the
  solution menu, and is kept when changing tumour and in the link to the view.
  If the filter hides the selected solution, the best of those shown is selected.
- `scripts/update_reports.py` regenerates the HTML report of completed runs in
  place from their results files, without refitting, keeping the old report.
  It needs results from version 0.6.2 or later.

### Fixed

- The read depth plot in the HTML report was unreadable for low purity samples,
  with all depths in a narrow peak and overlapping copy number ticks.  The
  allele and total views now each cover the range of the data and the depth
  expected for zero tumour copies, with ticks thinned if they are close
  together and the density curves evaluated on a finer grid.  The total view
  now includes segments that are not high quality, which were excluded along
  with most homozygous deletions.
- The modes of the minor depth used to initialize the haploid depths are now
  calculated from high quality segments only.  Segments with few genotyped
  reads and a spuriously low minor depth could form the lowest mode, setting
  the initial normal depth too low, so that LOH was missed in low purity
  samples.
- The minor depth modes varied with the random seed.  K-means is now run with
  20 initializations, where recent scikit-learn versions default to one, and
  the resampling of segments by length now applies its fixed seed, which was
  stored but never set.

## [0.6.5] - 2026-12-06

### Fixed

- The read depth plot in the HTML report drew the total depth against ticks
  for the expected depth of a single allele, so total peaks did not line up
  with integer copy numbers.  The plot now has an Allele / Total toggle,
  showing the major and minor depth with allele ticks, or the total depth
  with total copy number ticks that include both normal copies (#48).

## [0.6.4] - 2026-12-01

### Changed

- The bamtools sources are now part of the repo in `src/external/bamtools`,
  copied from the fork that was previously a git submodule, with its MIT
  license.  A plain clone, a GitHub tarball and a Docker build from the
  working tree no longer need the submodule checked out.

### Upgrading

- In an existing clone that has the submodule checked out, remove it before
  pulling, or git may refuse to replace it with the copied files:
  `git submodule deinit -f src/external/bamtools`, then
  `rm -rf src/external/bamtools .git/modules/src/external/bamtools`.

## [0.6.3] - 2026-11-28

### Added

- Breakpoints are optional.  Run the Nextflow pipeline without
  `--breakpoint_file`, or give a breakpoint file that is empty or has only a
  header, to infer copy number from read depth and allele ratios alone (#44).
- `scripts/check_truncated_seqdata.py` scans existing results for chromosomes
  whose seqdata extraction stopped early, see the fix below (#43).

### Fixed

- Seqdata extraction no longer stops early at a chunk of reads that are all
  filtered.  A pileup of discordant or soft clipped reads at an artifact
  locus, such as chr2:33.14 Mb in GRCh37, silently ended extraction for the
  rest of the chromosome, which then had zero depth and was called as a
  homozygous deletion (#43).
- The model no longer fails on an experiment with no breakpoints, and the
  empty breakpoint copy number table is written with its full set of columns
  (#44).

### Changed

- The Docker build sends only the files the install needs as its context,
  instead of the whole working tree, and mounts the source read only so a
  local install no longer writes build artifacts into the clone.
- The container includes samtools, needed by `remixt create_ref_data`.
- shapeit4 and bingraphsample link boost by name, so the image also builds
  natively on arm64.

### Upgrading

- Seqdata extracted with an earlier version may be truncated.  Run
  `scripts/check_truncated_seqdata.py` on existing results, and re-extract
  seqdata for any sample it reports.

## [0.6.2] - 2026-11-15

### Added

- Each solution's copy number table records why a segment is masked from the
  likelihood, in `is_short`, `is_high_depth` and `is_low_genotyped`.
- The copy number table gains the allele a and b read counts and
  `num_hap_blocks`, the number of haplotype blocks with allele specific reads.
- Results files gain a `/params` table with the max depth, min segment length,
  min proportion genotyped, max proportion divergent and the init id of the
  selected solution.
- `remixt write_results --solution` writes any solution by init id, and the
  yaml it writes includes the fit parameters.
- Tests that simulate an experiment and run init, fit, collate, the report and
  `write_results` on it, checking the mixture and copy number are recovered.

### Changed

- The report reads mask reasons, the max depth, the divergence limit and the
  selected solution from the results, instead of inferring them.
- `remixt write_results` writes the solution selected by collate, so it always
  agrees with `/cn` and the report.

### Fixed

- `remixt write_results` crashed on current numpy.
- The simulations run again on current numpy, scipy, pandas and networkx, and
  simulate the requested number of clones.
- `remixt plot_results` closes the results file.

### Removed

- `--likelihood_min_segment_length` and `--max_prop_diverge` from
  `remixt visualize_solutions` and the Nextflow report step, now read from the
  results.
- `--max_ploidy`, `--min_ploidy` and `--max_proportion_divergent` from
  `remixt write_results`.
- The pypeliner benchmark scripts, the wrappers for TITAN, THetA and CloneHD,
  the bokeh browser tools, `requirements.txt`, and the likelihood classes
  replaced by the Cython model.

### Upgrading

- Results and experiments from earlier versions lack the new columns and
  tables, and the report and `write_results` will not load them.  Rerun from
  the segment counts step.

## [0.6.1] - 2026-11-14

### Added

- A bin level read depth model, with a per sample GC curve and either a depth
  panel of normals or a mappability curve.  `nextflow/depth_panel.nf` builds
  the panel from normal bams or seqdata.
- The pipeline can start from existing seqdata and haplotypes.
- A standalone HTML report of all tumours, `remixt_report.html` in the output
  directory, with a cohort view and a per tumour view of every solution.  It
  needs no network access or results files to open.  The report marks
  segments masked from the likelihood.
- The container tag follows the pipeline version, set by `remixt_version` in
  `nextflow/nextflow.config`, and the pipeline can run straight from GitHub
  with `nextflow run amcpherson/remixt -r vX.Y.Z`.

### Fixed

- The depth panel mask is applied when fragments are read, so segment counts,
  bin counts and segment lengths drop the same fragments.  Previously masked
  counts were subtracted and could go negative when the two used different
  read filters.
- The depth factor of partly masked panel bins no longer counts the masked
  fraction twice.

### Removed

- The position level GC and mappability model, with its scripts and the
  `bias_method`, `do_gc_correction`, `do_mappability_correction`,
  `sample_gc_num_positions` and `gc_position_offset` params.
- The bokeh visualization, which no longer ran on bokeh 3, and the bokeh
  dependency.

## [0.6.0] - 2026-11-05

### Added

- A Nextflow pipeline, `nextflow/main.nf`, replacing the pypeliner workflow,
  parallel per chromosome and per model initialization.  Every input is a
  staged file, so `-resume` is fine grained and the pipeline runs without a
  shared filesystem.
- GRCh37 and GRCh38 support, with shapeit4 phasing for GRCh38 and shapeit2 for
  GRCh37.
- The mappability calculation as a Nextflow workflow,
  `nextflow/mappability.nf`.
- Deterministic runs: sampling, initialization and fitting are seeded with
  `--random_seed`, and repeat runs give identical output.
- Fits that fail to optimize are listed in a `failed_fits` table rather than
  failing the run.
- A Dockerfile with shapeit4, bingraphsample, shapeit2 and bwa, and a
  `pyproject.toml` build.

### Fixed

- Fits failed under scipy 1.15 and later on the line search message.
- `scipy.stats.binom_test`, removed in scipy 1.12, is replaced.
- The male chrX check for shapeit4 phasing.

### Removed

- pypeliner, with the `remixt run` and `remixt mappability_bwa` sub-commands.

[0.6.5]: https://github.com/amcpherson/remixt/compare/v0.6.4...v0.6.5
[0.6.4]: https://github.com/amcpherson/remixt/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/amcpherson/remixt/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/amcpherson/remixt/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/amcpherson/remixt/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/amcpherson/remixt/compare/v0.5.24...v0.6.0
