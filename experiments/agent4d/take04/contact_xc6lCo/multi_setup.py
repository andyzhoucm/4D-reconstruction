from pathlib import Path
s=Path('shells.py').read_text()
s=s.replace(' patch=keep', ''' # Discard isolated specks. Keep the two card piles separate.
 _,cc,stat,_=cv2.connectedComponentsWithStats(keep.astype('uint8'))
 areas=stat[:,4].copy();areas[0]=0
 stable=areas>=96 if cards else np.arange(len(areas))==areas.argmax()
 specks=keep&~stable[cc];keep=keep&stable[cc]
 assert not diagonal(keep).any()
 patch=keep''')
s=s.replace("metrics=dict(frame=i,","metrics=dict(frame=i,isolated=int(specks.sum()),islands=int(stable.sum()),")
s=s.replace("maps=dict(surface_z=", "maps=dict(removed_specks=specks,surface_z=")
s=s.replace("key+' / diagnostic'", "key+' / tracked layers'")
s=s.replace("run(d,render,len(rows))","if __name__=='__main__':run(d,render,len(rows))")
Path('multi/shells.py').write_text(s)
