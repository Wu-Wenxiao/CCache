"""Build a source-only ZIP after auditing, excluding Git/cache metadata."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from audit_release import ROOT, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    target = args.output.expanduser().resolve()
    if target.is_relative_to(ROOT):
        parser.error('Place the archive outside the source tree.')
    if target.exists():
        parser.error('Output already exists; choose a new archive path.')
    count, failures = audit()
    if failures:
        parser.error('\n'.join(failures))
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(ROOT.rglob('*')):
            relative = file.relative_to(ROOT)
            if '.git' in relative.parts or '__pycache__' in relative.parts or file.name == '.DS_Store' or not file.is_file():
                continue
            info = zipfile.ZipInfo('CCache/' + relative.as_posix())
            info.external_attr = (0o100755 if file.suffix == '.sh' else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, file.read_bytes())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Archive integrity check failed.')
        assert len(archive.namelist()) == count
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(target.suffix + '.sha256').write_text(f'{digest}  {target.name}\n')
    print(f'Packaged {count} audited files: {target.name}')
    print(f'SHA-256: {digest}')


if __name__ == '__main__':
    main()
