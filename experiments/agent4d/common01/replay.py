"""Offline replay of an existing common01 cache into a fresh take04 directory."""
import argparse
from pathlib import Path
import shutil
import json
import workflow

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=['blocks', 'cups', 'shuffle'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path('/root/agent4d_results/03_scene_composition').resolve()
    src = root / 'take03' / 'common01' / args.scene
    dst = args.output.resolve()
    if (root / 'take04') not in dst.parents:
        parser.error('Choose a new directory under take04')
    data = json.loads((src / 'input.json').read_text())
    count = {'blocks': 279, 'cups': 191, 'shuffle': 217}[args.scene]
    if len(data['rows']) != count:
        raise ValueError('Incomplete source sequence')
    dst.mkdir(parents=True, exist_ok=False)
    (dst / 'STATUS').write_text('diagnostic\n')
    for name in ('input.json', 'route.json', 'decisions.jsonl'):
        shutil.copyfile(src / name, dst / name)
    if args.scene == 'shuffle':
        for i in range(count):
            for k in (0, 1):
                name = f'{i}_{k}.png'
                shutil.copyfile(src / name, dst / name)
    workflow.run(dst)
    if len(json.loads((dst / 'metrics.json').read_text())) != count:
        raise ValueError('Incomplete output')

if __name__ == '__main__':
    main()
