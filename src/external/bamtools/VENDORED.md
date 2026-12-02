# Vendored bamtools

These sources are a copy of the `src/api`, `src/utils` and `src/shared`
directories of bamtools, taken from the fork at
https://github.com/amcpherson/bamtools at commit
`49659e16be491e5caf0afe0541cb039f78d474be` (bamtools v2.3.0 plus 6 commits).

The fork adds to upstream bamtools (https://github.com/pezmaster31/bamtools):

- a visitor in the pileup engine that is called when an alignment is
  discarded (`utils/bamtools_pileup_engine.*`)
- querying reference names and lengths from a fasta (`utils/bamtools_fasta.*`)
- fixes for C++17 / GCC 14 (`api/algorithms/Sort.h`,
  `api/internal/bam/BamMultiMerger_p.h`)

Only the files needed to build the `remixt.bamreader` extension are included.
The toolkit, third party code, docs and tests are left out.

bamtools is distributed under the MIT License, see `LICENSE` in this directory,
which must be kept with these sources.

This directory was previously a git submodule. To update it, copy the same
directories from a newer commit of the fork and update the commit above.
