"""Check an immutable take04 index against the server result files."""
from pathlib import Path
import json, hashlib, sys

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def check(root, data):
    for name, item in data.items():
        d = root / item['path']
        for filename, expected in item['sha256'].items():
            if digest(d / filename) != expected:
                raise ValueError(d / filename)
        rows = json.loads((d / item['input']).read_text())
        if isinstance(rows, dict):
            rows = rows['rows']
        ids = [r['id'] for r in rows]
        if ids != list(range(item['first'], item['last'] + 1)) or len(ids) != item['frames']:
            raise ValueError((name, 'input IDs'))
        for row in rows:
            for path in [row['rgb'], *row.get('masks', {}).values(), row.get('mask_depth'), row.get('exclude'), row.get('target_mask')]:
                if path and not Path(path).is_file():
                    raise FileNotFoundError(path)
        metrics = json.loads((d / 'metrics.json').read_text())
        if len(metrics) != len(ids):
            raise ValueError((name, 'metric count'))
        actual = [m['frame'] if isinstance(m, dict) else m[0] for m in metrics]
        if actual != (list(range(len(ids))) if item['path'].startswith('extra/') else ids):
            raise ValueError((name, 'metric IDs'))
        if 'baseline/tracks.json' in item['sha256']:
            if [r['id'] for r in json.loads((d/'baseline/tracks.json').read_text())] != ids:
                raise ValueError((name, 'comparison IDs'))
        print(name, len(ids), item['status'])

if __name__ == '__main__':
    check(Path(sys.argv[1]).resolve(), json.loads(Path(__file__).with_name('manifest.json').read_text()))
