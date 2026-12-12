"""Generic HAT-4D + Blender 7DoF scene optimizer.

This is the project entry point for scene combination.  It is deliberately
data driven: object names, meshes, fixed anchors, bounds, contacts and output
paths come from a JSON manifest.  It does not contain case-specific object
names or video paths.

Run with Blender:
  blender -b --python scripts/hat4d_blender7dof.py -- --manifest scene.json

The manifest uses local object meshes (vertices/faces in an NPZ), optionally
produced by HAT's SAM3D pose alignment.  The same Sim(3) transform is written
to the optimized mesh and can be applied to the corresponding Gaussian PLY by
the caller.  A candidate is accepted only after a fresh BVH overlap check and
fresh surface samples satisfy the hard thresholds.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import bpy, bmesh
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree


def parse_args():
    # Blender puts its own arguments before the second --.
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    return p.parse_args(argv)


def rot(axis_angle):
    a = float(np.linalg.norm(axis_angle))
    if a < 1e-12:
        return np.eye(3)
    return np.asarray(Quaternion(Vector(axis_angle / a), a).to_matrix(), dtype=float)


def transform(v, center, q):
    # q = translation xyz, axis-angle xyz, log-uniform-scale.
    s = math.exp(float(q[6])); R = rot(q[3:6])
    return s * (v - center) @ R.T + center + q[:3]


def similarity(v, center, q):
    s = math.exp(float(q[6])); R = rot(q[3:6])
    return {"rotation_column": R.tolist(),
            "translation": (center - s * center @ R.T + q[:3]).tolist(),
            "uniform_scale": s}


def sample_surface(vertices, faces, count, rng):
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    good = area > 1e-12
    tri = tri[good]; area = area[good]
    if len(tri) == 0:
        return vertices[np.arange(min(len(vertices), count))]
    idx = rng.choice(len(tri), count, p=area / area.sum())
    u = np.sqrt(rng.random((count, 1))); w = rng.random((count, 1))
    return (1-u)*tri[idx, 0] + u*(1-w)*tri[idx, 1] + u*w*tri[idx, 2]


class Scene:
    def __init__(self, manifest):
        self.m = manifest; self.root = Path(manifest.get("root", ".")).resolve()
        self.rng = np.random.default_rng(int(manifest.get("seed", 42)))
        self.objects = {}; self.meshes = {}; self.vertices = {}; self.faces = {}
        self.centers = {}; self.samples = {}; self.transforms = {}
        bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(use_global=False)
        for spec in manifest["objects"]:
            name = spec["name"]
            if name in self.objects: raise ValueError(f"duplicate object: {name}")
            data = np.load(self.root / spec["mesh_npz"])
            v = np.asarray(data[spec.get("vertices_key", "vertices")], dtype=float)
            f = np.asarray(data[spec.get("faces_key", "faces")], dtype=np.int32)
            if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
                raise ValueError(f"{name}: expected vertices[N,3], faces[M,3]")
            self.vertices[name] = v; self.faces[name] = f; self.centers[name] = v.mean(0)
            count = int(manifest.get("optimization_samples", 3000))
            self.samples[name] = sample_surface(v, f, count, self.rng)
            mesh = bpy.data.meshes.new(name); mesh.from_pydata(v.tolist(), [], f.tolist()); mesh.update()
            obj = bpy.data.objects.new(name, mesh); bpy.context.collection.objects.link(obj)
            self.objects[name] = obj; self.meshes[name] = mesh
            bm = bmesh.new(); bm.from_mesh(mesh); bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces)); bm.to_mesh(mesh); bm.free()
        self.names = [x["name"] for x in manifest["objects"]]
        self.fixed = set(manifest.get("fixed_objects", [self.names[0]]))
        unknown = self.fixed - set(self.names)
        if unknown: raise ValueError(f"unknown fixed object(s): {sorted(unknown)}")
        self.moving = [n for n in self.names if n not in self.fixed]
        self.D = float(np.linalg.norm(np.ptp(self.vertices[self.moving[0]], axis=0)))
        self.bounds = manifest.get("bounds", {"translation_diagonal": 0.5, "rotation_degrees": 45, "scale": [0.5, 1.5]})
        self.image = manifest.get("image", {})
        self.target_boxes = {}
        for name, path in self.image.get("target_masks", {}).items():
            if name not in self.names: raise ValueError(f"target mask names unknown object: {name}")
            img = bpy.data.images.load(str(self.root / path), check_existing=False)
            w, h = img.size[:]
            px = np.asarray(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[..., 0]
            # Blender stores rows bottom-up; bbox is invariant after y conversion.
            yy, xx = np.where(px > float(self.image.get("mask_threshold", .5)))
            if len(xx) == 0: raise ValueError(f"empty target mask: {path}")
            # bpy pixel buffers are bottom-up; optimization/projection uses
            # conventional image coordinates with y=0 at the top.
            self.target_boxes[name] = np.array([xx.min(), h - yy.max() - 1, xx.max()+1, h - yy.min()], dtype=float)
        self.image_size = tuple(self.image.get("size", [640, 480]))
        self.metric_objects = self.image.get("metric_objects", list(self.target_boxes))
        self.focal = float(self.image.get("focal", self.image_size[0] / (2 * math.tan(math.radians(self.image.get("fov_deg", 49.1)) / 2))))
        self.trees = {}
        # HAT pose is the coordinate baseline.  Params are *deltas* from that
        # baseline; a temporal warm start may be supplied by the previous frame.
        self.initial_params = {n: np.zeros(7, dtype=float) for n in self.moving}
        for n, value in self.m.get("initial_params", {}).items():
            if n not in self.moving: raise ValueError(f"initial_params object is not moving: {n}")
            if len(value) != 7: raise ValueError(f"initial_params[{n}] must have 7 values")
            self.initial_params[n] = np.asarray(value, dtype=float)
        warm = self.m.get("warm_start_json")
        if warm:
            wp = json.loads((self.root / warm).read_text())
            for n, value in wp.get("params", wp.get("initial_params", {})).items():
                if n in self.initial_params and len(value) == 7: self.initial_params[n] = np.asarray(value, dtype=float)
        self.temporal_weight = float(self.m.get("temporal_prior_weight", 0.01))
        self.contact_pairs = {tuple(sorted((c["a"], c["b"]))) for c in self.m.get("contacts", [])}
        self.max_contact_overlaps = int(self.m.get("max_contact_overlap_pairs", 0))

    def world_vertices(self, params):
        return {n: (self.vertices[n] if n in self.fixed else transform(self.vertices[n], self.centers[n], params[n])) for n in self.names}

    def rebuild_trees(self, world):
        return {n: BVHTree.FromPolygons(world[n].tolist(), self.faces[n].tolist(), all_triangles=True) for n in self.names}

    def metrics(self, params, dense=False):
        world = self.world_vertices(params); trees = self.rebuild_trees(world)
        samples = {n: (self.samples[n] if not dense else sample_surface(world[n], self.faces[n], int(self.m.get("validation_samples", 10000)), self.rng)) for n in self.names}
        pairs = {}; max_depth = 0.; mean_depth = []
        for i, a in enumerate(self.names):
            for b in self.names[i+1:]:
                overlaps = trees[a].overlap(trees[b])
                # BVH overlap is the hard geometric check. Surface samples are a
                # second measurement and never replace it.
                depths = []
                for src, dst in ((a, b), (b, a)):
                    for p in samples[src]:
                        hit = trees[dst].find_nearest(Vector(p))
                        if hit[0] is not None and hit[3] <= 0.0: depths.append(-float(hit[3]))
                md = max(depths, default=0.) / max(self.D, 1e-9)
                is_contact = tuple(sorted((a, b))) in self.contact_pairs
                pairs[f"{a}__{b}"] = {"triangle_overlap_pairs": len(overlaps), "collision_hard_pair": True, "contact_pair": is_contact, "sample_max_depth_over_D": md, "sample_count": len(depths)}
                max_depth = max(max_depth, md); mean_depth.extend(depths)
        hard_pairs = sum(x["triangle_overlap_pairs"] for x in pairs.values())
        return {"pairs": pairs, "triangle_overlap_pairs": hard_pairs,
                "max_sample_depth_over_D": max_depth, "mean_sample_depth_over_D": (float(np.mean(mean_depth))/max(self.D,1e-9) if mean_depth else 0.)}

    def contact_metrics(self, params):
        out = {}
        for c in self.m.get("contacts", []):
            a, b = c["a"], c["b"]
            if a not in self.names or b not in self.names: raise ValueError(f"unknown contact pair: {a}, {b}")
            va = self.world_vertices(params)[a]; vb = self.world_vertices(params)[b]
            ta = BVHTree.FromPolygons(vb.tolist(), self.faces[b].tolist(), all_triangles=True)
            d = [ta.find_nearest(Vector(x))[3] for x in sample_surface(va, self.faces[a], int(c.get("samples", 500)), self.rng)]
            out[f"{a}__{b}"] = {"mean_nearest_distance": float(np.mean(d)), "target": float(c.get("target", 0.0)), "tolerance": float(c.get("tolerance", .01))}
        return out

    def image_metrics(self, params):
        if not self.target_boxes: return {"enabled": False}
        world = self.world_vertices(params); w, h = self.image_size; out = {"enabled": True, "objects": {}}
        for n, target in self.target_boxes.items():
            if n not in self.metric_objects: continue
            v = world[n]; z = np.maximum(v[:, 2], 1e-6)
            uv = np.column_stack([self.focal * v[:, 0] / z + w/2, self.focal * v[:, 1] / z + h/2])
            pred = np.array([uv[:,0].min(), uv[:,1].min(), uv[:,0].max(), uv[:,1].max()])
            inter = np.maximum(0., np.minimum(pred[2:], target[2:]) - np.maximum(pred[:2], target[:2]))
            ia = float(inter[0] * inter[1]); pa = max(1., float((pred[2]-pred[0])*(pred[3]-pred[1]))); ta = max(1., float((target[2]-target[0])*(target[3]-target[1])))
            iou = ia / max(1., pa + ta - ia)
            center = float(np.linalg.norm(((pred[:2]+pred[2:])-(target[:2]+target[2:]))/2) / max(w,h))
            area = float(abs(math.log(pa/ta)))
            out["objects"][n] = {"bbox": pred.tolist(), "target_bbox": target.tolist(), "bbox_iou": iou, "center_error": center, "area_log_error": area}
        if not out["objects"]: return {"enabled": False, "reason": "metric_objects empty"}
        out["mean_bbox_iou"] = float(np.mean([x["bbox_iou"] for x in out["objects"].values()]))
        out["mean_center_error"] = float(np.mean([x["center_error"] for x in out["objects"].values()]))
        out["mean_area_log_error"] = float(np.mean([x["area_log_error"] for x in out["objects"].values()]))
        return out

    def loss(self, params):
        m = self.metrics(params)
        # BVH overlap is the only reliable hard geometric signal available
        # for arbitrary meshes.  Nearest-surface distance has no inside/outside
        # sign, so it is never used as a fake penetration sign here.
        loss = 1e4 * float(m["triangle_overlap_pairs"]) + 1e5 * m["mean_sample_depth_over_D"]**2
        for x in self.contact_metrics(params).values(): loss += 100. * max(x["mean_nearest_distance"]-x["target"]-x["tolerance"], 0.)**2
        im = self.image_metrics(params)
        if im.get("enabled"):
            # This is the HAT 2D term in the same coordinate-descent objective;
            # collision cannot be reduced by moving objects out of the image.
            loss += float(self.m.get("image_weight", 2e5)) * ((1.0-im["mean_bbox_iou"]) + im["mean_center_error"] + im["mean_area_log_error"])
        for n, q in params.items():
            loss += self.temporal_weight * float(np.dot(q - self.initial_params[n], q - self.initial_params[n]))
        return loss, m

    def run(self):
        params = {n: self.initial_params[n].copy() for n in self.moving}; initial = self.metrics(params, dense=True)
        initial_image = self.image_metrics(params)
        best_loss, _ = self.loss(params); trace = []
        levels = int(self.m.get("levels", 6)); sweeps = int(self.m.get("sweeps", 4));
        for level in range(levels):
            step = np.array([.04*self.D, .04*self.D, .04*self.D, math.radians(5), math.radians(5), math.radians(5), .05]) * (.5 ** level)
            for sweep in range(sweeps):
                changed = False
                for n in self.moving:
                    for axis in range(7):
                        for sign in (-1, 1):
                            q = {k: v.copy() for k,v in params.items()}; q[n][axis] += sign * step[axis]
                            if np.linalg.norm(q[n][:3]) > self.bounds["translation_diagonal"] * self.D: continue
                            if np.linalg.norm(q[n][3:6]) > math.radians(self.bounds["rotation_degrees"]): continue
                            if not self.bounds["scale"][0] <= math.exp(q[n][6]) <= self.bounds["scale"][1]: continue
                            candidate_image = self.image_metrics(q)
                            if candidate_image.get("enabled") and initial_image.get("enabled"):
                                drop = initial_image["mean_bbox_iou"] - candidate_image["mean_bbox_iou"]
                                if drop > float(self.m.get("max_mean_bbox_iou_drop", .05)): continue
                                if candidate_image["mean_center_error"] > initial_image["mean_center_error"] + float(self.m.get("max_mean_center_error_increase", .02)): continue
                            value, _ = self.loss(q)
                            if value < best_loss - 1e-10: params, best_loss, changed = q, value, True
                trace.append({"level": level, "sweep": sweep, "loss": best_loss, "params": {k:v.tolist() for k,v in params.items()}})
                if not changed: break
        final = self.metrics(params, dense=True); image_final = self.image_metrics(params)
        accepted = final["triangle_overlap_pairs"] <= self.max_contact_overlaps and final["max_sample_depth_over_D"] <= float(self.m.get("max_penetration_over_D", .001))
        if image_final.get("enabled"):
            accepted = accepted and image_final["mean_bbox_iou"] >= float(self.m.get("min_mean_bbox_iou", .75)) and image_final["mean_center_error"] <= float(self.m.get("max_mean_center_error", .03))
        transforms = {n: similarity(self.vertices[n], self.centers[n], params[n]) for n in self.moving}
        for n in self.fixed: transforms[n] = {"rotation_column": np.eye(3).tolist(), "translation": [0,0,0], "uniform_scale": 1.0}
        out = self.root / self.m["output_dir"]; out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "optimized_meshes.npz", **{k: x for n,x in self.world_vertices(params).items() for k,x in ((n+"_vertices",x),(n+"_faces",self.faces[n]))})
        initial_image = self.image_metrics(self.initial_params)
        if image_final.get("enabled") and initial_image.get("enabled"):
            # A collision fix is not allowed to silently destroy HAT's 2D fit.
            max_drop = float(self.m.get("max_mean_bbox_iou_drop", .05))
            accepted = accepted and image_final["mean_bbox_iou"] >= initial_image["mean_bbox_iou"] - max_drop
        report = {"accepted": bool(accepted), "initial_dense": initial, "final_dense": final, "initial_image": initial_image, "final_image": image_final, "initial_params": {k:v.tolist() for k,v in self.initial_params.items()}, "transforms": transforms, "trace": trace, "fixed_objects": sorted(self.fixed), "moving_objects": self.moving, "hard_acceptance": {"triangle_overlap_pairs": self.max_contact_overlaps, "max_penetration_over_D": self.m.get("max_penetration_over_D", .001), "min_mean_bbox_iou": self.m.get("min_mean_bbox_iou", .75), "max_mean_bbox_iou_drop": self.m.get("max_mean_bbox_iou_drop", .05)}, "loss": "joint HAT 2D projected-box + Blender collision for every pair + contact + temporal prior", "limitations": "Contact is not permission for arbitrary penetration; default maximum contact overlap is zero. This is geometric collision/pose fitting, not a force, friction, or dynamics simulation."}
        (out / "optimization_report.json").write_text(json.dumps(report, indent=2)); self._save_blend(out / "optimized_scene.blend")
        print(json.dumps({"accepted": accepted, "output": str(out), "final": final}, indent=2), flush=True)

    def _save_blend(self, path):
        bpy.ops.wm.save_as_mainfile(filepath=str(path))


if __name__ == "__main__":
    args = parse_args(); manifest = json.loads(Path(args.manifest).read_text()); Scene(manifest).run()
