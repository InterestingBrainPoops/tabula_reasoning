"""Pack src/*.py (LF bytes) -> tar.gz -> base64 -> parts of <= 8000 bytes for files_upload_text.
Writes bundle/bundle.partNN and bundle/manifest.json (name, sha256, size). Verifies round-trip."""
import base64, glob, hashlib, io, json, os, sys, tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
OUT = os.path.join(ROOT, 'bundle')
PART = int(os.environ.get('BUNDLE_PART', 8000))  # files_upload_text caps a part at 8 KB; files_create does not


def main():
    import subprocess
    try:  # record the commit the bundle was built from (the job container has no git)
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', 'src'], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
    except Exception:
        commit, dirty = '', False
    with open(os.path.join(SRC, 'buildinfo.py'), 'wb') as f:
        f.write(f"COMMIT = '{commit}{'+dirty' if dirty else ''}'\n".encode())
    files = sorted(f for f in glob.glob(os.path.join(SRC, '*.py'))
                   if not os.path.basename(f).startswith(('bench', 'fast')))  # benchmarks stay out of job bundles
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=9) as tf:
        for f in files:
            data = open(f, 'rb').read().replace(b'\r\n', b'\n')
            ti = tarfile.TarInfo(os.path.basename(f))
            ti.size = len(data)
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    b64 = base64.b64encode(raw)
    parts = [b64[i:i + PART] for i in range(0, len(b64), PART)]
    os.makedirs(OUT, exist_ok=True)
    for old in glob.glob(os.path.join(OUT, 'bundle.part*')):
        os.remove(old)
    man = []
    for i, p in enumerate(parts):
        name = f'bundle.part{i:02d}'
        with open(os.path.join(OUT, name), 'wb') as f:
            f.write(p)
        man.append(dict(name=name, sha256=hashlib.sha256(p).hexdigest(), size=len(p)))
    # round-trip check
    back = base64.b64decode(b''.join(open(os.path.join(OUT, m['name']), 'rb').read() for m in man))
    with tarfile.open(fileobj=io.BytesIO(back), mode='r:gz') as tf:
        for f in files:
            assert tf.extractfile(os.path.basename(f)).read() == open(f, 'rb').read().replace(b'\r\n', b'\n')
    json.dump(dict(files=[os.path.basename(f) for f in files], tar_sha256=hashlib.sha256(raw).hexdigest(),
                   parts=man), open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    print(json.dumps(man, indent=1))
    print('tar.gz bytes', len(raw), 'parts', len(parts), file=sys.stderr)


if __name__ == '__main__':
    main()
