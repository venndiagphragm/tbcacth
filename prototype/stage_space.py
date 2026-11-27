"""Stage the allowlisted Gradio Space, including ignored private model artifacts."""
from __future__ import annotations
import argparse,hashlib,json,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROTO=ROOT/'prototype'
PRIVATE=PROTO/'.local'
MODEL=ROOT/'research/.local/models/active_full'
BEATS=ROOT/'research/pretrained/v5/BEATs_iter3_plus_AS2M.pt'
CHECKPOINT='pretrained/v5/BEATs_iter3_plus_AS2M.pt'


def fail(message):raise SystemExit(message)


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def regular(path,label):
    if path.is_symlink() or not path.is_file():fail(f'Missing or unsafe input: {label}')
    current=path.parent
    while current!=ROOT.parent:
        if current.is_symlink():fail(f'Symlink is not allowed: {current.relative_to(ROOT)}')
        if current==ROOT:break
        current=current.parent
    return path


def checked_tree(root,suffixes=None):
    if root.is_symlink() or not root.is_dir():fail(f'Missing or unsafe input: {root.relative_to(ROOT)}')
    files=[]
    for path in sorted(root.rglob('*')):
        if path.is_symlink():fail(f'Symlink is not allowed: {path.relative_to(ROOT)}')
        if path.is_file() and (suffixes is None or path.suffix in suffixes):files.append(path)
    return files


def copy_file(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    requested=Path(args.out).absolute();private=PRIVATE.absolute()
    if any(parent.is_symlink() for parent in requested.parents if parent==private or private in parent.parents):
        fail('Output path must not contain symlink directories.')
    if requested.is_symlink():fail('Output must not be a symlink.')
    out=requested.resolve()
    try:out.relative_to(private.resolve())
    except ValueError:fail('Output must be a new private path under prototype/.local/.')
    if out==private.resolve() or out.exists():fail(f'Output already exists: {args.out}')
    if not out.parent.is_dir():fail('Output parent must exist.')

    modules=checked_tree(ROOT/'research/src',{'.py'});vendor=ROOT/'research/src/vendor_beats'
    required=[
        PROTO/'space_app.py',PROTO/'inference.py',PROTO/'requirements.txt',PROTO/'runtime_config.json',PROTO/'demo.json',
        ROOT/'research/assets_v5.json',MODEL/'bundle.joblib',MODEL/'bundle.sha256',MODEL/'manifest.json',BEATS,
        PROTO/'deploy/space-requirements.txt',PROTO/'deploy/space-readme.md',ROOT/'THIRD_PARTY_NOTICES.md',
        vendor/'LICENSE',
    ]
    for path in required:regular(path,str(path.relative_to(ROOT)))
    if not modules:fail('No tracked Python source modules found under research/src.')
    manifest=json.loads((MODEL/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('candidate_id')!='full_blend_equal' or manifest.get('selected_fold')!=0:
        fail('Private model manifest does not identify full_blend_equal fold zero.')
    digest=sha256(MODEL/'bundle.joblib');recorded=(MODEL/'bundle.sha256').read_text(encoding='ascii').strip()
    if digest!=recorded or digest!=manifest.get('export_sha256'):fail('Private model bundle checksum mismatch.')
    assets=json.loads((ROOT/'research/assets_v5.json').read_text(encoding='utf-8'))
    asset=next((item for item in assets['assets'] if item.get('path')==CHECKPOINT),None)
    if not asset or sha256(BEATS)!=asset.get('sha256'):fail('Pinned BEATs checkpoint checksum mismatch.')
    demo=json.loads((PROTO/'demo.json').read_text(encoding='utf-8'))
    if not isinstance(demo,dict) or not {'audio','audio_seconds','ppg_samples','clinical_demo','notice'}<=demo.keys():
        fail('Authorized demo asset does not match the expected schema.')
    if not isinstance(demo['audio'],str) or not isinstance(demo['audio_seconds'],(int,float)) or not isinstance(demo['ppg_samples'],list) or not isinstance(demo['clinical_demo'],dict) or not isinstance(demo['notice'],str):
        fail('Authorized demo asset has invalid field types.')

    out.mkdir(parents=True)
    copy_file(PROTO/'deploy/space-readme.md',out/'README.md')
    copy_file(PROTO/'deploy/space-requirements.txt',out/'requirements.txt')
    copy_file(PROTO/'space_app.py',out/'app.py')
    copy_file(ROOT/'THIRD_PARTY_NOTICES.md',out/'THIRD_PARTY_NOTICES.md')
    for name in ('inference.py','requirements.txt','runtime_config.json','demo.json'):
        copy_file(PROTO/name,out/'prototype'/name)
    for source in modules:copy_file(source,out/'research/src'/source.relative_to(ROOT/'research/src'))
    copy_file(vendor/'LICENSE',out/'research/src/vendor_beats/LICENSE')
    copy_file(ROOT/'research/assets_v5.json',out/'research/assets_v5.json')
    for name in ('bundle.joblib','bundle.sha256','manifest.json'):
        copy_file(MODEL/name,out/'research/.local/models/active_full'/name)
    copy_file(BEATS,out/'research'/CHECKPOINT)
    print(f'Staged Gradio Space under {out}')


if __name__=='__main__':main()
