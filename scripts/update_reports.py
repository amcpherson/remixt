"""Regenerate the HTML report of existing remixt results in place.

The report is made only from the results HDF5 files, so reports of completed
runs can be given the features of a newer version without refitting.

Each directory is the output of a run, with a results_manifest.tsv table of
sample_id and results_h5, and the remixt_report.html to replace.  The new
report is written in full before it replaces the old one, which is kept as
remixt_report.<version>.html, named by the version that made it.  The results
of remixt versions before 0.6.2 do not have all that the report needs, they
are listed as failed and their report is not changed.

Usage:
  python update_reports.py DIR [DIR ...]                    list what would be done
  python update_reports.py --output_dir NEW DIR [DIR ...]   write reports elsewhere
  python update_reports.py --apply DIR [DIR ...]            replace the reports

Directories can also be given in a file, one per line, with --dirs_file.
Prints one row per directory, and exits with status 1 if any failed.
"""

import argparse
import csv
import html
import multiprocessing
import os
import re
import shutil
import sys

import remixt
import remixt.visualize


MANIFEST_NAME = 'results_manifest.tsv'
REPORT_NAME = 'remixt_report.html'


def read_manifest(run_dir):
    """Results filename of each tumour, in the order used by the pipeline."""
    with open(os.path.join(run_dir, MANIFEST_NAME)) as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not rows:
        raise ValueError(f'no results in {MANIFEST_NAME}')
    return {row['sample_id']: row['results_h5'] for row in sorted(rows, key=lambda r: r['sample_id'])}


def read_report_info(report_filename):
    """Title of a report and the remixt version that made it."""
    with open(report_filename, encoding='utf-8') as f:
        page = f.read()
    title = re.search(r'<title>(.*?)</title>', page, re.DOTALL)
    version = re.search(r'"version":\s*"([^"]*)"', page)
    if title is None or version is None:
        raise ValueError(f'{report_filename} is not a remixt report')
    return html.unescape(title.group(1)), version.group(1) or 'unknown'


def replace_report(new_filename, report_filename, backup_filename):
    """Put a new report in place of the old one, keeping the old one.

    An existing backup is not overwritten, it is an earlier report of that version.
    """
    shutil.copymode(report_filename, new_filename)
    if not os.path.exists(backup_filename):
        shutil.copy2(report_filename, backup_filename)
    os.replace(new_filename, report_filename)


def update_report(run_dir, apply=False, output_dir=None):
    """Update the report of one run, returns the action taken and a detail."""
    report_filename = os.path.join(run_dir, REPORT_NAME)
    if not os.path.isfile(report_filename) or os.path.islink(report_filename):
        raise ValueError(f'no {REPORT_NAME} to update')

    results_filenames = read_manifest(run_dir)
    missing = [f for f in results_filenames.values() if not os.path.isfile(f)]
    if missing:
        raise ValueError(f'missing results {", ".join(missing)}')

    title, version = read_report_info(report_filename)
    detail = f'{len(results_filenames)} tumours, {version} to {remixt.__version__}'

    if output_dir is not None:
        name = os.path.basename(os.path.normpath(run_dir))
        new_filename = os.path.join(output_dir, f'{name}.{REPORT_NAME}')
        remixt.visualize.create_report(results_filenames, new_filename, title=title)
        return 'written', f'{detail}, {new_filename}'

    if not os.access(run_dir, os.W_OK):
        raise ValueError('directory is not writable')
    if not apply:
        return 'would update', detail

    backup_filename = os.path.join(run_dir, f'remixt_report.{version}.html')
    new_filename = os.path.join(run_dir, f'.{REPORT_NAME}.{os.getpid()}.tmp')
    try:
        remixt.visualize.create_report(results_filenames, new_filename, title=title)
        read_report_info(new_filename)
        replace_report(new_filename, report_filename, backup_filename)
    finally:
        if os.path.exists(new_filename):
            os.remove(new_filename)
    return 'updated', f'{detail}, old report kept as {os.path.basename(backup_filename)}'


def run(args):
    """Update one run, a failure is reported and does not stop the others."""
    run_dir, apply, output_dir, version = args
    if version:
        remixt.__version__ = version
    try:
        return (run_dir,) + update_report(run_dir, apply=apply, output_dir=output_dir)
    except Exception as e:
        return run_dir, 'failed', f'{type(e).__name__}: {e}'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dirs', nargs='*', metavar='DIR', help='Output directory of a run')
    parser.add_argument('--dirs_file', help='File of run directories, one per line')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--apply', action='store_true', help='Replace the reports')
    action.add_argument('--output_dir', help='Write the new reports here, and change nothing else')
    parser.add_argument('--workers', type=int, default=1, help='Number of reports to make at once')
    parser.add_argument('--report_version', help='Version to give in the reports, for running from a checkout')
    args = parser.parse_args()

    run_dirs = list(args.run_dirs)
    if args.dirs_file:
        with open(args.dirs_file) as f:
            run_dirs.extend(line.strip() for line in f if line.strip())
    run_dirs = list(dict.fromkeys(os.path.abspath(d) for d in run_dirs))
    if not run_dirs:
        parser.error('no run directories given')
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    tasks = [(d, args.apply, args.output_dir, args.report_version) for d in run_dirs]
    counts = {}
    with multiprocessing.Pool(args.workers) as pool:
        for row in pool.imap(run, tasks):
            print('\t'.join(row), flush=True)
            counts[row[1]] = counts.get(row[1], 0) + 1

    print(', '.join(f'{n} {action}' for action, n in counts.items()), file=sys.stderr)
    return 1 if counts.get('failed') else 0


if __name__ == '__main__':
    sys.exit(main())
