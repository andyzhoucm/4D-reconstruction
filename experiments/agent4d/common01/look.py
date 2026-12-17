from fit_track import *
from agent.data import rgb
from policy import sheet
L=W/'long01'
def panel(files,name,region=None):
 rows=[]
 for p in files:
  im=rgb(p)
  if region:im=im.crop(region)
  rows.append((p.stem,im))
 sheet(rows,4,238).save(R/(name+'.jpg'))
if __name__=='__main__':
 a=sorted(next((L/'full').glob('0032*')).glob('*.png'));panel(a[::12],'cupmap',(470,300,1640,1020))
 d=next((R/'full').glob('0020*'));panel(sorted(d.glob('*.png'))[::14],'cardmap')