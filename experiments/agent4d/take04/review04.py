from policy import Policy,sheet,Image
from pathlib import Path
import json
for name,ids,question in [
 ('blocks',[175,212,251,268,278],'Inspect occluding edges. Which middle block is nearer (pink or red or unknown)? Identify support of blue and relation to orange. Include key nearer.'),
 ('cups',[0,27,31,38,44,95,138,159,166],'Identify when pink cube is visible, covered or reappearing. Distinguish reflection. Should early visible cube be fixed? Include key early.'),
 ('shuffle',[0,80,108,150,180,216],'Look for reflective right cards vs table and gripper boundaries. Should bright cards be retained? Include key right.')]:
 d=Path(name);rows=json.load(open(d/'input.json'))['rows']
 ims=[]
 for i in ids:
  im=Image.open(rows[i]['rgb'])
  if name=='blocks':im=im.crop((180,220,420,460))
  if name=='cups':im=im.crop((600,300,1500,940))
  ims.append((str(i),im))
 sheet(ims,3,410).save(d/'review04_0.jpg',quality=94)
