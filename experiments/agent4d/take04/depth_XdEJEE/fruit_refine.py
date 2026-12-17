from pathlib import Path
s=Path('release/berry.py').read_text()
s=s.replace('angle+=.69*residual_angle','angle+=np.clip(.69*residual_angle,-.35,.35)')
s=s.replace("write(d/'pose.json'", """# Fit through intermittent reacquisition. Leave all measured pre-occlusion poses intact.
D=np.diff(np.eye(n-81),2,axis=0)
weights=.18+np.clip(obs[81:,2]/650,0,1)
pos[81:]=np.linalg.solve(np.diag(weights)+.48*D.T@D,weights[:,None]*pos[81:])
for i in range(81,n):
 states[i].update(center=pos[i].tolist(),velocity=(pos[i]-pos[i-1]).tolist())
write(d/'pose.json'""")
Path('fruit2/berry.py').write_text(s)
