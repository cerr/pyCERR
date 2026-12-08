#!/usr/bin/env python3
"""Check files for protected health information (PHI) before it is committed.

Scans text files for patterns that real patient data leaves behind in code,
mostly inside data paths: DICOM-style person names (``SURNAME^GIVEN``),
upper-case names in folder names, medical-record-style numbers used as folder
names, dated study folders, institutional DICOM UIDs and social security
numbers. Matches are reported as ``file:line: category`` with the matched text
masked, so the report itself never repeats PHI.

Usage::

    python tools/check_phi.py --staged        # files staged for commit (pre-commit hook)
    python tools/check_phi.py --all           # every tracked file (CI)
    python tools/check_phi.py FILE [FILE ...] # given files

Exit status is 1 when anything is found. A line that is a known false positive
can be marked with ``phi-ok`` in a comment on that line. Use made-up data in
tests and examples; names in ``ALLOWED_NAMES`` are accepted.

Enable the pre-commit hook once per clone::

    git config core.hooksPath tools/git-hooks
"""
import argparse
import os
import re
import subprocess
import sys

# Synthetic names that may appear in tests and docs.
ALLOWED_NAMES = {'Doe^Jane', 'Doe^John', 'Test^Patient', 'Anonymous^Anonymous'}

# This checker and its tests describe the patterns, so they are not scanned.
SKIP_PATHS = {'tools/check_phi.py', 'tests/test_check_phi.py'}

SKIP_EXTENSIONS = (
    '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.ico', '.svg', '.pdf',
    '.dcm', '.ima', '.nii', '.nrrd', '.mha', '.mhd', '.gz', '.zip', '.mat',
    '.pkl', '.h5', '.hdf5', '.npy', '.npz', '.pt', '.pth', '.onnx',
    '.whl', '.so', '.pyd', '.dll', '.exe',
)

# Path separators as they appear in source: '/', '\' or an escaped '\\'.
SEP = r'(?:/|\\\\?)'

PATTERNS = [
    ('DICOM person name (SURNAME^GIVEN)',
     re.compile(r"\b[A-Z][A-Za-z'-]*[A-Za-z]\^[A-Z][A-Za-z'-]*[A-Za-z]")),
    ('upper-case name next to an ID',
     re.compile(r'(?<![A-Za-z])[A-Z]{3,}_[A-Z]{3,}(?:_[A-Z])?[-_]\d{5,}')),
    ('record-number folder in a path',
     re.compile(SEP + r'(?:[A-Za-z]*_)?\d{7,10}(?=' + SEP + r'|[_\'"]|$)')),
    ('patient number in a file name',
     re.compile(r'(?i)patient_?\d{7,}')),
    ('dated study folder (D<date> or <date>-<UID>)',
     re.compile(SEP + r'(?:D(?:19|20)\d{2}_\d{2}_\d{2}|(?:19|20)\d{6}-1\.\d)')),
    ('institutional DICOM UID',
     re.compile(r'\b1\.2\.840\.(?!10008\b)\d+(?:\.\d+){5,}')),
    ('social security number',
     re.compile(r'\b\d{3}-\d{2}-\d{4}\b')),
]


def mask(text):
    """Keep the shape of a match but hide its letters and digits."""
    return re.sub(r'[A-Za-z]', 'x', re.sub(r'\d', '9', text))


def _inUrl(line, start):
    """True if position ``start`` is inside a URL such as ``https://host/123``."""
    token = re.split(r'[\s\'"(<]', line[:start])[-1]
    return '://' in token


def scanText(text):
    """Return ``(lineNumber, category, maskedMatch)`` for each finding."""
    findings = []
    for lineNum, line in enumerate(text.splitlines(), start=1):
        if 'phi-ok' in line:
            continue
        for category, rx in PATTERNS:
            for m in rx.finditer(line):
                if m.group(0) in ALLOWED_NAMES or _inUrl(line, m.start()):
                    continue
                findings.append((lineNum, category, mask(m.group(0))))
    return findings


def _isText(data):
    return b'\x00' not in data[:8192]


def _git(*args):
    return subprocess.run(['git'] + list(args), capture_output=True, check=True).stdout


def _sources(args):
    """Yield ``(path, bytes)`` for the files to scan."""
    if args.staged:
        names = _git('diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z')
        for path in filter(None, names.decode().split('\0')):
            yield path, _git('show', ':' + path)       # the staged version
    elif args.all:
        for path in filter(None, _git('ls-files', '-z').decode().split('\0')):
            if os.path.isfile(path):
                with open(path, 'rb') as f:
                    yield path, f.read()
    else:
        for path in args.files:
            with open(path, 'rb') as f:
                yield path, f.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--staged', action='store_true', help='scan files staged for commit')
    group.add_argument('--all', action='store_true', help='scan every tracked file')
    parser.add_argument('files', nargs='*', help='files to scan')
    args = parser.parse_args(argv)
    if not (args.staged or args.all or args.files):
        parser.error('give --staged, --all or files to scan')

    nFound = 0
    for path, data in _sources(args):
        if (path.replace('\\', '/') in SKIP_PATHS or path.lower().endswith(SKIP_EXTENSIONS)
                or not _isText(data)):
            continue
        for lineNum, category, masked in scanText(data.decode('utf-8', errors='replace')):
            print(f'{path}:{lineNum}: possible PHI, {category}: {masked}')
            nFound += 1
    if nFound:
        print(f'\n{nFound} possible PHI finding(s). Remove the data, use made-up '
              "values, or mark a false positive with 'phi-ok' on that line.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
