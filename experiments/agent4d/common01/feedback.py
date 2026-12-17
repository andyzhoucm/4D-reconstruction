from memorymovie import *
from pathlib import Path
for folder in sys.argv[1:]:
 d=Path(folder).resolve();rows=read(d/'tracks.json');focus=read(d/'focus.json')
 areas=np.array([mask(next(iter(r['masks'].values()))).sum() for r in rows])
 if focus['motion']!='RIGID' or (areas<.2*np.percentile(areas,95)).mean()<.1:continue
 images=[rgb(d/'focus_0.jpg')]+[rgb(p) for p in sorted(d.glob('choose_*.jpg'))]
 tracks=sorted(d.glob('m[0-9]*.png'))
 a=Policy(d,3).ask('occlusion','Feedback: visible area collapses for target '+focus['target']+'. Observed area history '+str(areas.tolist())+'. Select PERIODIC if a persistent rigid object repeatedly swings past a stationary obstruction, otherwise INTERPOLATE. Select one ID for the static object blocking the target from the panels of SAM masks; return 0 only if absent. JSON dictionary: tool (PERIODIC or INTERPOLATE), blocker (integer), reason.',images,lambda x:x['tool'] in ('PERIODIC','INTERPOLATE') and x['blocker'] in range(len(tracks)+1))
 if a['blocker']:a['mask']=str(tracks[a['blocker']-1])
 write(d/'feedback.json',a);print(a)