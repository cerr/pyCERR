"""Tests for the PHI check (``tools/check_phi.py``) and its pre-commit hook.

All identifiers here are made up.
"""
import os
import shutil
import subprocess
import sys

import pytest

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(repoRoot, 'tools'))
import check_phi  # noqa: E402

FAKE_ID = '12345678'


def _categories(text):
    return [cat for _, cat, _ in check_phi.scanText(text)]


@pytest.mark.parametrize('line, category', [
    ("f = 'Fakename^Testcase_CT.nii'", 'DICOM person name'),
    (r"d = r'L:\data\FAKENAME_TESTCASE_M-" + FAKE_ID[:6] + "'", 'upper-case name next to an ID'),
    (r"d = r'\\server\share\cohort\\" + FAKE_ID + r"\CT'", 'record-number folder in a path'),
    ("d = '/data/cohort/" + FAKE_ID + "/CT'", 'record-number folder in a path'),
    ("f = 'moving/0_patient_" + FAKE_ID + "_CT.nii.gz'", 'patient number in a file name'),
    (r"d = r'L:\cohort\ab\D2000_01_01\CT'", 'dated study folder'),
    (r"d = r'N:\cohort\20000101-1.2.3.4\CT'", 'dated study folder'),
    ("uid = '1.2.840.99999.1.2.3.4.5.6'", 'institutional DICOM UID'),
    ("ssn = '000-12-3456'", 'social security number'),
])
def test_flags_phi_patterns(line, category):
    cats = _categories(line)
    assert any(c.startswith(category) for c in cats), cats


@pytest.mark.parametrize('line', [
    "ds.PatientName = 'Doe^Jane'",                                   # allowed synthetic name
    "# https://stackoverflow.com/questions/" + FAKE_ID + "/answer",   # URL, not a data path
    "nVox = " + FAKE_ID,                                              # number in code
    "sopClass = '1.2.840.10008.5.1.4.1.1.66.3'",                      # standard DICOM UID
    "x = a / " + FAKE_ID,                                             # division
    "d = '/data/cohort/" + FAKE_ID + "/CT'  # phi-ok",                # marked false positive
])
def test_ignores_non_phi(line):
    assert _categories(line) == []


def test_report_masks_the_match():
    (_, _, masked), = check_phi.scanText("f = 'Fakename^Testcase'")
    assert 'Fakename' not in masked and masked == 'xxxxxxxx^xxxxxxxx'


def test_checker_skips_itself(monkeypatch):
    monkeypatch.chdir(repoRoot)
    assert check_phi.main(['tools/check_phi.py', 'tests/test_check_phi.py']) == 0


@pytest.mark.skipif(shutil.which('git') is None, reason='needs git')
def test_pre_commit_hook_blocks_staged_phi(tmp_path):
    """The hook rejects a commit with PHI and allows one without."""
    repo = tmp_path / 'repo'
    (repo / 'tools' / 'git-hooks').mkdir(parents=True)
    shutil.copy(os.path.join(repoRoot, 'tools', 'check_phi.py'), repo / 'tools')
    shutil.copy(os.path.join(repoRoot, 'tools', 'git-hooks', 'pre-commit'),
                repo / 'tools' / 'git-hooks')
    os.chmod(repo / 'tools' / 'git-hooks' / 'pre-commit', 0o755)

    def git(*args):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.org'] + list(args),
                              cwd=repo, capture_output=True, text=True)

    git('init', '-q')
    git('config', 'core.hooksPath', 'tools/git-hooks')
    git('add', 'tools')
    assert git('commit', '-qm', 'tools').returncode == 0

    (repo / 'bad.py').write_text("d = '/data/cohort/" + FAKE_ID + "/CT'\n")
    git('add', 'bad.py')
    res = git('commit', '-qm', 'bad')
    assert res.returncode != 0
    assert 'record-number folder' in res.stdout + res.stderr
    assert FAKE_ID not in res.stdout + res.stderr          # the report is masked

    (repo / 'bad.py').write_text("d = '/data/cohort/case01/CT'\n")
    git('add', 'bad.py')
    assert git('commit', '-qm', 'clean').returncode == 0
