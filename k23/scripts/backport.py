"""Generate a read-only mount source from three unmodified vLLM files."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
src, dest = (Path(s).resolve() for s in sys.argv[1:])
files = json.loads((root/'environment.json').read_text())['backport']['files']
def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected file digest for {path.name}. Check the vLLM revision.')
for name, digests in files.items():
    verify(src/name,digests['stock'])
dest.mkdir(parents=True,exist_ok=False)
for name in files:
    (dest/name).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/name,dest/name)
subprocess.run(['patch','-s','-p1','-i',str(root/'patches/75503.patch')],cwd=dest,check=True)
for name, digests in files.items():
    verify(dest/name,digests['mounted'])
print('Verified all three backported files.')
