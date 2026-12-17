"""Agent4D unified diagnostic workflow. Run from project root in agent4d.
python <common01>/run.py --rgb /path/to/numbered_pngs --output /path/to/new_run
python <common01>/run.py --cache /path/to/scene/input.json --output /path/to/new_run
"""
from pathlib import Path
import argparse,subprocess,sys,shutil,json
from acquire import prepare
from resolve import recover
from route import plan
from workflow import run
R=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser()
 g=p.add_mutually_exclusive_group(required=True);g.add_argument('--rgb',type=Path);g.add_argument('--cache',type=Path)
 p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 d=args.output.resolve();d.mkdir(exist_ok=False,parents=True)
 if args.rgb:
  try:prepare(args.rgb.resolve(),d)
  except RuntimeError as e:
   if 'Invalid policy response: choose' not in str(e):raise
   recover(d)
  for tool in ['new_assets.py','feedback.py']:
   subprocess.run([sys.executable,str(R/tool),str(d)],check=True)
 else:
  shutil.copyfile(args.cache,d/'input.json');plan(d)
 run(d)
if __name__=='__main__':main()