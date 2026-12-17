"""Re-render one long diagnostic in an isolated take04 subdirectory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from verify import check, json

here = Path(__file__).resolve().parent
server = Path('/root/agent4d_results/03_scene_composition/take04').resolve()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=['0080', '0078', '0103'])
    key = parser.parse_args().key
    entry = json.loads((here/'manifest.json').read_text())[key]
    check(server, {key: entry})
    old = server / entry['path']
    out = Path(tempfile.mkdtemp(prefix='replay_long_', dir=server))
    print(out, flush=True)
    d = out / key
    d.mkdir()
    for name in ['tracks.json', 'select.json', 'decisions.jsonl', 'review.json',
                 'override.json', 'boxes.npy', 'yaw.npy', 'source.json', 'seed.json']:
        if (old/name).exists():
            shutil.copy2(old/name, d/name)
    (d/'baseline').mkdir()
    for name in ['tracks.json', 'movie.mp4']:
        shutil.copy2(old/'baseline'/name, d/'baseline'/name)
    scripts = here/'novel01/long02'
    sys.path[:0] = [str(scripts), str(server/'novel01'), '/root/projects/4D-reconstruction']
    os.chdir(out)
    from long import main as render
    render(key)
    subprocess.run([sys.executable, str(scripts/'checklong.py'), key], check=True)
    print('Review diagnostic output in', d)

if __name__ == '__main__':
    main()
