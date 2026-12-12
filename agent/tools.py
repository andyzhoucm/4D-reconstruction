"""Configured process boundaries. The VLM can only choose enumerated actions."""
from pathlib import Path
import os
import subprocess
import math
import numpy as np
from .data import read,write,mask,inspect,rgb,tile

ROOT = Path(__file__).resolve().parents[1]


class Offline:
    """Deterministic fixtures only. No generated file here is a 3D prediction."""
    def sam(self, folder, target, name, jobs):
        result = []
        for j,(frame,seed) in enumerate(jobs):
            p = folder/f"{j}.jpg"
            inspect(frame,name).save(p)
            result.append(dict(id=folder.name+"_"+str(j),views=str(p),source=frame["id"],
                               quality=.6 if frame==target else .85))
        return result

    def align(self,folder,target,current,variant):
        ok = folder.name != "align_001"
        return dict(accepted=ok, overlaps=0 if ok else 6, asset=target["rgb"],
                    selected={k:v["id"] for k,v in current.items()}, synthetic=True)

    def l4gm(self,folder,segment,asset):
        rows = []
        for frame in segment[1:]:
            i = frame["id"]
            fail = i==4
            path = folder/f"{i}.png"
            tile([rgb(frame["rgb"]),rgb(asset if fail else frame["rgb"])]).save(path)
            rows.append(dict(id=i,iou=.42 if fail else .91,asset=frame["rgb"],comparison=str(path)))
        return dict(frames=rows,synthetic=True)


class Live:
    def __init__(self,cfg):
        self.cfg = cfg
        self.template = read(cfg["template"])
        image = self.template["image"]
        self.focal = image.get("focal") or image["size"][0]/(2*math.tan(math.radians(image["fov_deg"])/2))
        if set(cfg["objects"]) != {o["name"] for o in self.template["objects"]}:
            raise ValueError("Template objects and tracks differ")
        if any("faces_a" in c for c in self.template.get("contacts",[])):
            raise ValueError("Face IDs cannot be reused across regenerated meshes")

    def invoke(self,folder,tool,args,allow_reject=False):
        prefix = self.cfg["commands"][tool]
        if not isinstance(prefix,list) or not prefix:
            raise ValueError("Commands must be argv arrays")
        env = {k:v for k,v in os.environ.items() if not k.startswith("AGENT_")}
        with (folder/(tool+".log")).open("w") as log:
            proc = subprocess.run(prefix+list(map(str,args)),cwd=ROOT,env=env,
                                  stdout=log,stderr=subprocess.STDOUT,
                                  timeout=self.cfg.get("timeout",1800))
        if proc.returncode and not allow_reject:
            raise RuntimeError(f"{tool} failed. Check {folder}/{tool}.log")
        return proc.returncode

    def sam(self,folder,target,name,jobs):
        from .geometry import fit, move, register, transfer, quality
        items = [dict(rgb=frame["rgb"],mask=frame["masks"][name],seed=seed,
                      path=str(folder/f"raw{j}.npz")) for j,(frame,seed) in enumerate(jobs)]
        write(folder/"job.json",dict(repo=str(Path(self.cfg["sam_repo"]).resolve()),
              pipeline=str(Path(self.cfg["pipeline"]).resolve()),items=items))
        self.invoke(folder,"sam",[ROOT/"agent/sam_worker.py",folder/"job.json"])
        result = []
        for j,item in enumerate(items):
            raw = Path(item["path"])
            with np.load(raw) as data:
                g,f,v = data["g"],data["f"],data["v"]
                T = fit(g[:,:3],data["camera"])
                if not np.allclose(move(g[:,:3],T),data["camera"],atol=1e-4,rtol=1e-4):
                    raise ValueError("SAM scene conversion is not a similarity")
                v,g = move(v,T),transfer(g,T)
            if j==0:
                template = v
            else:
                T = register(v,template)
                v,g = move(v,T),transfer(g,T)
            path = folder/f"candidate{j}.npz"
            np.savez(path,v=v,f=f,g=g)
            score = quality(v,template,mask(target["masks"][name]),self.focal)
            result.append(dict(id=folder.name+"_"+str(j),path=str(path),views=str(raw.with_suffix(".jpg")),
                               source=jobs[j][0]["id"],seed=item["seed"],quality=score))
        return result

    def align(self,folder,target,current,variant):
        from .geometry import transfer
        m = read(self.cfg["template"])
        for k in ("initial_params","warm_start_json"):
            m.pop(k,None)
        m.update(root=str(ROOT),output_dir=str(folder))
        m["image"]["target_masks"] = {n:target["masks"][n] for n in current}
        m["objects"] = [dict(name=o["name"],mesh_npz=current[o["name"]]["path"],
                             vertices_key="v",faces_key="f") for o in m["objects"]]
        if variant:
            for stage in m["gpu"]["stages"]:
                stage[-1] *= .5
            m["gpu"]["weights"]["collision"] *= 2
        path = folder/"manifest.json"
        write(path,m)
        self.invoke(folder,"sim3",["scripts/optimize_sim3.py","--manifest",path])
        rc = self.invoke(folder,"blender",["-b","--factory-startup","--python-exit-code","1",
                         "--python","scripts/validate_sim3.py","--","--manifest",path],True)
        report = read(folder/"optimization_report.json")
        if rc and report["status"] != "rejected":
            raise RuntimeError(f"Blender error in {folder}")
        result = {k:report[k] for k in ("accepted","triangle_overlap_pairs","contacts",
                  "sampled_depth_over_D","unchecked_interiors","initial_iou","final_iou")}
        if report["accepted"] is not True:
            return result
        groups = []
        for name,candidate in current.items():
            tr = report["transforms"][name]
            T = np.array(tr["rotation_column"]),tr["uniform_scale"],np.array(tr["translation"])
            with np.load(candidate["path"]) as data:
                groups.append(transfer(data["g"],T))
        gs = np.vstack(groups)
        np.save(folder/"camera_gaussians.npy",gs)
        # CV camera (+x right,+y down,+z forward) to front orbit (+z looks toward origin).
        z = float(np.median(gs[:,2]))
        if z <= 0:
            raise ValueError("Check camera convention")
        ratio = (2*math.tan(math.radians(49.1)/2)*self.focal/max(m["image"]["size"]))
        scale = 1.5*ratio/z
        canonical = transfer(gs,(np.diag([1.,-1.,-1.]),scale,np.array([0.,0.,scale*z])))
        np.save(folder/"anchor.npy",canonical)
        result.update(asset=str(folder/"anchor.npy"),canonical_scale=scale,center_depth=z)
        return result

    def l4gm(self,folder,segment,asset):
        job = dict(repo=str(Path(self.cfg["l4_repo"]).resolve()),
                   weights=str(Path(self.cfg["weights"]).resolve()),asset=asset,
                   folder=str(folder),frames=segment)
        write(folder/"job.json",job)
        self.invoke(folder,"l4gm",[ROOT/"agent/l4_worker.py",folder/"job.json"])
        return read(folder/"result.json")
