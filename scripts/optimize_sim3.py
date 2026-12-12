"""GPU single-frame Sim(3) refinement. Run from the repository root."""
import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sim3_common import read_scene, samples, contact_points, warm_params


def pose(q, center):
    x, y, z = q[3:6].unbind()
    o = x*0
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o]).reshape(3, 3)
    # Rodrigues with a regular derivative at zero.
    a = q[3:6].norm()
    R = torch.eye(3, device=q.device, dtype=q.dtype) + torch.sinc(a/math.pi)*K
    R = R + .5*torch.sinc(a/(2*math.pi)).square()*(K@K)
    s = q[6].exp()
    return R, s, center + q[:3] - s*(center @ R.T)


def apply(p, T):
    R, s, t = T
    return s*(p @ R.T) + t


def make_grid(v, f, resolution, cache):
    import open3d as o3d
    import trimesh
    key = hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
    path = cache / f"v1-{key}-{resolution}.npz"
    if path.exists():
        with np.load(path) as data:
            return data["grid"], data["lo"], data["hi"], bool(data["closed"])
    # Identify open surfaces after welding seam duplicates, without altering render faces.
    mesh = trimesh.Trimesh(v, f, process=True)
    closed = bool(mesh.is_watertight)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f.astype(np.uint32)))
    pad = np.ptp(v, axis=0).max()*.12
    lo, hi = v.min(0)-pad, v.max(0)+pad
    x, y, z = [np.linspace(a, b, resolution, dtype=np.float32) for a, b in zip(lo, hi)]
    grid = np.empty((len(z), len(y), len(x)), np.float32)
    for i in range(0, len(z), 8):
        zz, yy, xx = np.meshgrid(z[i:i+8], y, x, indexing="ij")
        p = o3d.core.Tensor(np.stack([xx, yy, zz], -1))
        if closed:
            d = scene.compute_signed_distance(p, nsamples=3).numpy()
        else:
            # Unsigned thin shell proxy only. Never infer solid interiors from open meshes.
            d = scene.compute_distance(p).numpy() - float((hi-lo).max())/(resolution-1)
        grid[i:i+8] = d
    if not np.isfinite(grid).all():
        raise ValueError("Invalid distance grid")
    np.savez(path, grid=grid, lo=lo, hi=hi, closed=closed)
    return grid, lo, hi, closed


def distance(p, T, field):
    R, s, t = T
    grid, lo, hi = field
    local = ((p-t) @ R)/s
    clipped = local.clamp(lo, hi)
    uvw = 2*(clipped-lo)/(hi-lo)-1
    d = F.grid_sample(grid[None, None], uvw.view(1, 1, 1, -1, 3),
                      padding_mode="border", align_corners=True).flatten()
    return s*(d + (local-clipped).norm(dim=-1))


def clip_coords(v, image):
    w, h = image["size"]
    focal = image.get("focal") or w/(2*math.tan(math.radians(image["fov_deg"])/2))
    x, y, z = v.unbind(1)
    near, far = image.get("clip", [.001, 1000.])
    # Tensor row 0 is image top. Map +camera y to increasing raster row.
    return torch.stack([2*focal*x/w, 2*focal*y/h,
                        ((far+near)*z-2*far*near)/(far-near), z], 1)


def main():
    import nvdiffrast.torch as dr
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    m, root, meshes, moving, D = read_scene(args.manifest)
    cfg, image = m["gpu"], m["image"]
    out = root / m["output_dir"]
    if args.smoke:
        out = out.with_name(out.name+"_smoke")
    out.mkdir(parents=True, exist_ok=True)
    # An interrupted rerun must not leave a previous pass in this output folder.
    for name in ("candidate.json", "optimization_report.json", "optimized_scene.blend"):
        (out/name).unlink(missing_ok=True)
    cache = out.parent / "sdf_cache"
    cache.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch required")
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    rng = np.random.default_rng(m.get("seed", 42))
    stages = [[.25, 3, 512, .005]] if args.smoke else cfg["stages"]
    names = list(meshes)
    contacts = m.get("contacts", [])
    ctx = dr.RasterizeCudaContext()
    tensor = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
    vertices, centers, points, fields, modes = {}, {}, {}, {}, {}
    triangles, labels, masks = [], [], []
    offset = 0
    for i, (n, (v, f)) in enumerate(meshes.items()):
        vertices[n], centers[n] = tensor(v), tensor(v.mean(0))
        points[n] = tensor(samples(v, f, max(stage[2] for stage in stages), rng))
        triangles.append(f+offset)
        labels.append(np.full(len(f), i+1, np.int64))
        offset += len(v)
        with Image.open(root / image["target_masks"][n]) as im:
            mask = np.asarray(im.convert("L")) > 127
            if im.size != tuple(image["size"]) or not mask.any():
                raise ValueError(f"Invalid mask {n}")
            masks.append(mask)
        g, lo, hi, closed = make_grid(v, f, 48 if args.smoke else cfg["resolution"], cache)
        fields[n] = tensor(g), tensor(lo), tensor(hi)
        modes[n] = "signed" if closed else "open_shell"
        print(n, modes[n], flush=True)
    patches = [tensor(contact_points(c, meshes[c["a"]], rng)) for c in contacts]
    faces = torch.as_tensor(np.concatenate(triangles), device="cuda", dtype=torch.int32)
    ids = torch.as_tensor(np.concatenate([[0], *labels]), device="cuda", dtype=torch.long)
    palette = torch.eye(len(names)+1, device="cuda")[:, 1:]
    target = tensor(np.stack(masks))[None]
    unit = tensor([D, D, D, 1, 1, 1, 1])
    q = torch.nn.Parameter(tensor(warm_params(m, root, moving))/unit)
    bounds = m["bounds"]

    @torch.no_grad()
    def project():
        for part, radius in [(q[:, :3], bounds["translation_diagonal"]),
                             (q[:, 3:6], math.radians(bounds["rotation_degrees"]))]:
            part.mul_((radius/part.norm(dim=1, keepdim=True).clamp_min(1e-9)).clamp_max(1))
        q[:, 6].clamp_(*map(math.log, bounds["scale"]))

    project()
    prior = q.detach().clone()
    zero = tensor([0]*7)

    def transforms():
        delta = dict(zip(moving, q*unit))
        return {n: pose(delta.get(n, zero), centers[n]) for n in names}

    def render(T, size, aa):
        world = torch.cat([apply(vertices[n], T[n]) for n in names])
        clip = clip_coords(world, image)[None].contiguous()
        rast, _ = dr.rasterize(ctx, clip, faces, resolution=size, grad_db=False)
        pix = palette[ids[rast[..., 3].long()]]
        if aa:
            pix = dr.antialias(pix.contiguous(), rast, clip, faces)
        return pix.permute(0, 3, 1, 2)

    def ious(pred, truth):
        inter = (pred*truth).sum((0, 2, 3))
        return inter/((pred+truth).sum((0, 2, 3))-inter).clamp_min(1e-8)

    @torch.no_grad()
    def measure(tag):
        pred = render(transforms(), list(target.shape[-2:]), False)
        for n, mask in zip(names, pred[0]):
            Image.fromarray((mask.cpu().numpy()*255).astype("uint8")).save(out/f"{tag}_{n}.png")
        return dict(zip(names, ious(pred, target).tolist()))

    initial = measure("initial")
    torch.cuda.synchronize()
    ready = time.perf_counter()
    trace = []
    weights = cfg["weights"]
    for ratio, steps, count, lr in stages:
        size = [max(8, round(d*ratio/8)*8) for d in target.shape[-2:]]
        truth = F.interpolate(target, size=size, mode="area")
        optimizer = torch.optim.Adam([q], lr=lr)
        best, state = float("inf"), None
        for step in range(steps+1):
            optimizer.zero_grad(set_to_none=True)
            T = transforms()
            pred = render(T, size, True)
            mask_loss = 1-ious(pred, truth).mean()
            world = {n: apply(points[n][:count], T[n]) for n in names}
            penalties = []
            for a, b in itertools.permutations(names, 2):
                if a in moving or b in moving:
                    d = distance(world[a], T[b], fields[b])/D
                    p = F.relu(cfg["margin_over_D"]-d)
                    penalties.append(p.square().mean()+.1*p.max().square())
            collision = torch.stack(penalties).mean()
            contact = q.new_zeros(())
            for c, patch in zip(contacts, patches):
                a, b = c["a"], c["b"]
                d = distance(apply(patch, T[a]), T[b], fields[b]).abs()
                k = max(1, round(len(patch)*c.get("fraction", .01)))
                gap = (d.topk(k, largest=False).values.mean()-c.get("target", 0)).abs()
                contact = contact + (F.relu(gap-.5*c["tolerance"])/D).square()
            reg = (q-prior).square().sum(1).mean()
            terms = dict(mask=mask_loss, collision=collision, contact=contact, prior=reg)
            loss = sum(weights[key]*value for key, value in terms.items())
            val = loss.item()
            if not math.isfinite(val):
                raise FloatingPointError("Nonfinite objective")
            if val < best:
                best, state = val, q.detach().clone()
            if step in (0, steps) or step % 25 == 0:
                trace.append(dict(size=size, step=step, loss=val,
                                  **{k: v.item() for k, v in terms.items()}))
                print(trace[-1], flush=True)
            if step == steps:
                break
            if step == 0:
                grad = torch.autograd.grad(mask_loss, q, retain_graph=True)[0]
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("Invalid silhouette gradient")
                trace[-1]["mask_grad_norm"] = grad.norm().item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q], 1., error_if_nonfinite=True)
            optimizer.step()
            project()
        with torch.no_grad():
            q.copy_(state)
    torch.cuda.synchronize()
    done = time.perf_counter()
    final = measure("final")
    T = transforms()
    arrays, serialized = {}, {}
    for n in names:
        R, s, t = T[n]
        arrays[n+"_vertices"] = apply(vertices[n], T[n]).detach().cpu().numpy()
        arrays[n+"_faces"] = meshes[n][1]
        serialized[n] = dict(rotation_column=R.tolist(), uniform_scale=s.item(), translation=t.tolist())
    np.savez(out/"optimized_meshes.npz", **arrays)
    report = dict(accepted=False, status="pending_blender", smoke=args.smoke,
                  params=dict(zip(moving, (q*unit).tolist())), transforms=serialized,
                  initial_iou=initial, final_iou=final, fields=modes, trace=trace,
                  setup_seconds=ready-start, optimization_seconds=done-ready, manifest=m)
    (out/"candidate.json").write_text(json.dumps(report, indent=2))
    print(out, initial, final, flush=True)


if __name__ == "__main__":
    main()
