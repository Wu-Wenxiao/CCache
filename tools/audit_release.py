"""Check the source tree for private paths, credentials and unexpected artifacts.

Reports file/line/category only, never the matched secret. This is a heuristic
scan, not a guarantee that arbitrary future data is safe to publish.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'private host path': re.compile(r'/(?:inspire|Users|home|root|mnt|opt/conda)/'),
    'cluster account identifier': re.compile(r'\b[a-z][a-z0-9_]*-\d{12}\b', re.I),
    'access token': re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,}|hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16})'),
    'private key': re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'credential assignment': re.compile(r'''(?i)(?:api_key|access_token|password|secret_key)\s*=\s*["'][^"'\n]{8,}["']'''),
}
ALLOWED_SUFFIXES = {'.py', '.sh', '.md', '.txt', '.json'}


def audit():
    failures = []
    count = 0
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if '.git' in relative.parts or '__pycache__' in relative.parts or path.name == '.DS_Store':
            continue
        if path.is_symlink():
            failures.append(f'{relative}: symlink is not allowed')
            continue
        if not path.is_file():
            continue
        count += 1
        if path.suffix not in ALLOWED_SUFFIXES and path.name not in {'.gitignore', '.gitattributes'}:
            failures.append(f'{relative}: unexpected artifact type')
        try:
            content = path.read_text(encoding='utf-8')
        except UnicodeError:
            failures.append(f'{relative}: binary artifact')
            continue
        # The scanner contains detection expressions, not account configuration.
        if path.resolve() != Path(__file__).resolve():
            for number, line in enumerate(content.splitlines(), 1):
                for category, pattern in PATTERNS.items():
                    if pattern.search(line):
                        failures.append(f'{relative}:{number}: {category}')
        if path.suffix == '.py':
            try:
                ast.parse(content, filename=str(relative))
            except SyntaxError as exc:
                failures.append(f'{relative}:{exc.lineno}: syntax error')
        elif path.suffix == '.sh':
            result = subprocess.run(['bash', '-n', str(path)], capture_output=True)
            if result.returncode:
                failures.append(f'{relative}: shell syntax error')
    return count, failures


if __name__ == '__main__':
    count, failures = audit()
    print(f'Checked {count} source/documentation files; {len(failures)} findings.')
    for failure in failures:
        print(failure)
    sys.exit(bool(failures))
