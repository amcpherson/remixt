import importlib.util
import os
import pathlib

import pytest

import remixt.visualize


SCRIPT = pathlib.Path(__file__).parents[1] / 'scripts' / 'update_reports.py'
OLD_REPORT = '<title>A &amp; B</title>{"report":{"title":"A & B","version":"0.6.3"}}'
NEW_REPORT = '<title>A &amp; B</title>{"report":{"title":"A & B","version":"0.6.6"}}'


@pytest.fixture
def update_reports():
    spec = importlib.util.spec_from_file_location('update_reports', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_dir(tmp_path):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    rows = ['sample_id\tresults_h5']
    for sample_id in ('T02', 'T01'):
        (run_dir / f'{sample_id}.h5').write_text('')
        rows.append(f'{sample_id}\t{run_dir}/{sample_id}.h5')
    (run_dir / 'results_manifest.tsv').write_text('\n'.join(rows) + '\n')
    (run_dir / 'remixt_report.html').write_text(OLD_REPORT)
    os.chmod(run_dir / 'remixt_report.html', 0o664)
    return run_dir


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def create_report(results_filenames, html_filename, title):
        calls.append((list(results_filenames), title))
        pathlib.Path(html_filename).write_text(NEW_REPORT)

    monkeypatch.setattr(remixt.visualize, 'create_report', create_report)
    return calls


def contents(run_dir):
    return {p.name: p.read_text() for p in run_dir.glob('*') if p.suffix == '.html'} | {
        p.name: '' for p in run_dir.glob('.*')}


def test_dry_run_changes_nothing(update_reports, run_dir, calls):
    assert update_reports.update_report(run_dir)[0] == 'would update'
    assert calls == []
    assert contents(run_dir) == {'remixt_report.html': OLD_REPORT}


def test_output_dir_leaves_run_unchanged(update_reports, run_dir, calls, tmp_path):
    assert update_reports.update_report(run_dir, output_dir=tmp_path)[0] == 'written'
    assert (tmp_path / 'run.remixt_report.html').read_text() == NEW_REPORT
    assert contents(run_dir) == {'remixt_report.html': OLD_REPORT}


def test_apply_replaces_and_keeps_old(update_reports, run_dir, calls):
    assert update_reports.update_report(run_dir, apply=True)[0] == 'updated'
    assert calls == [(['T01', 'T02'], 'A & B')]
    assert contents(run_dir) == {
        'remixt_report.html': NEW_REPORT, 'remixt_report.0.6.3.html': OLD_REPORT}
    assert (run_dir / 'remixt_report.html').stat().st_mode & 0o777 == 0o664


def test_failure_leaves_run_unchanged(update_reports, run_dir, monkeypatch):
    def create_report(results_filenames, html_filename, title):
        pathlib.Path(html_filename).write_text('partial')
        raise KeyError('params')

    monkeypatch.setattr(remixt.visualize, 'create_report', create_report)
    result = update_reports.run((run_dir, True, None, None))
    assert result[1] == 'failed'
    assert contents(run_dir) == {'remixt_report.html': OLD_REPORT}
