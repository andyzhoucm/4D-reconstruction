from policy import *
from pathlib import Path
for s,opts,prompt in [
('blocks',['RIGHT_FRONT','LEFT_FRONT','UNKNOWN'],'Middle layer at end: select nearer side by occlusion. State support and color order in reason.'),
('cups',['LOCK','MOVE','UNKNOWN'],'Determine motion of pink block before occlusion. LOCK for stationary.'),
('shuffle',['KEEP','REMOVE','UNKNOWN'],'Should the bright right extension of the card stack be retained? Explain boundary with gripper.')]:
 d=Path(s)
 try:
  a=Policy(d,3).ask('decision04',prompt+' Choose one action from '+str(opts)+'. Strict JSON dictionary {"action":"value","reason":"Chinese evidence"}. No coordinates, no point arrays.',[Image.open(d/'review04_0.jpg')],lambda a:a['action'] in opts)
  (d/'decision04.json').write_text(json.dumps(a,ensure_ascii=False))
 except Exception as e:print(type(e).__name__)
