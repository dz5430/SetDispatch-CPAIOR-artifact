"""Verify a release archive and safely install only its declared data and models."""
from pathlib import Path
import argparse,json,hashlib,shutil,zipfile
from verify_artifacts import ROOT,sha,main as verify
def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);args=p.parse_args()
    mf=json.loads((ROOT/'docs/evaluation_artifact_manifest.json').read_text())
    if sha(args.archive)!=mf['archive_sha256']:raise ValueError('Archive SHA-256 mismatch')
    expected={e['path']:e for e in mf['files']}
    with zipfile.ZipFile(args.archive) as z:
        if len(z.namelist())!=len(expected) or set(z.namelist())!=set(expected):raise ValueError('Archive member inventory mismatch')
        # Validate all members and destination conflicts before writing any file.
        for name,e in expected.items():
            dest=(ROOT/name).resolve()
            if not dest.is_relative_to(ROOT) or Path(name).parts[0] not in {'data','models','results'}:raise ValueError('Unsafe artifact path')
            content=z.read(name)
            if len(content)!=e['bytes'] or hashlib.sha256(content).hexdigest()!=e['sha256']:raise ValueError(f'Member mismatch: {name}')
            if dest.exists() and sha(dest)!=e['sha256']:raise FileExistsError(f'Preserving different existing file: {dest}')
        for name,e in expected.items():
            dest=ROOT/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                with z.open(name) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
    verify()
if __name__=='__main__':main()
