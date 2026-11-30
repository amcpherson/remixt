# TODO for ReMixT

## General

* Rename

## Build and install

* Decide whether the Docker image is the only supported install, and update the README install section to match
  * The README leads with pip and conda installs, but PyPI stops at 0.5.23 and the README calls the conda package out of date
  * The pip build instructions use the deprecated `python setup.py build_ext --force sdist`, use `python -m build --sdist` and `twine upload` instead
  * If conda is dropped, remove `conda/`, `build_conda.sh`, `run_build_conda.sh` and `deploy_anaconda.sh`
  * If PyPI is dropped, remove `build_pip.sh` and `run_build_pip.sh`, which pin numpy 1.21.6 on a yum based image
* Move the Docker base image off `continuumio/miniconda3`, which stops receiving updates after Miniconda 26.7.x, to `anaconda/miniconda`

## Benchmarking

* Use real data (in seqdata format) to generate simulated genomes with real reads

## Refactor

* Rank solutions by BIC or similar to discern solutions with different numbers of clones
* Output all solutions in some easy to navigate directory structure

## Algorithm

* Learn parameters based on large amounts of real data
* Revisit parameter settings
* Mixing proportion output as DNA proportion and also cell proportion

