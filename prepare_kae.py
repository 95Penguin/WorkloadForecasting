"""Import optional KAE sources from an existing local upstream checkout."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='KAE-Informer folder containing models/ and utils/')
    args=p.parse_args()
    expected=json.loads((ROOT/'configs/kae_files.json').read_text())
    ready={}
    for name,digest in expected.items():
        raw=(args.source/name).read_bytes()
        data=raw.replace(b'from models.',b'from vendor.kae.models.').replace(
            b'from utils.',b'from vendor.kae.utils.')
        if hashlib.sha256(data).hexdigest()!=digest:
            p.error(f'{name}: check the upstream revision and line endings')
        dest=ROOT/'vendor/kae'/name
        if dest.exists() and dest.read_bytes()!=data:
            p.error(f'{dest} has local changes')
        ready[dest]=data
    for dest,data in ready.items():
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as stream:
                stream.write(data)
    print('Verified all six KAE files.')


if __name__=='__main__':
    main()
