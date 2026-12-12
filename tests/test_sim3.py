import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from sim3_common import samples, contact_points, warm_params, passes, read_scene


class SceneTests(unittest.TestCase):
    def test_sampling(self):
        v = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], float)
        f = np.array([[0,1,2], [0,2,3]])
        rng = np.random.default_rng
        p = contact_points({"faces_a":[1], "samples":100}, (v, f), rng(1))
        self.assertTrue(np.all(p[:, 0] == 0))
        np.testing.assert_allclose(p, samples(v, f[1:], 100, rng(1)))
        np.testing.assert_allclose(p*2+3, samples(v*2+3, f[1:], 100, rng(1)), atol=1e-6)

    def test_warm(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"start.json"
            for data in [{"trace":[{"params":{"a":[1]*7}}]}, {"params":{"a":[1]*7}}]:
                data["initial_params"] = {"a":[0]*7}
                path.write_text(json.dumps(data))
                q = warm_params({"warm_start_json":"start.json"}, Path(td), ["a"])
                np.testing.assert_equal(q, np.ones((1, 7)))

    def test_manifest(self):
        m = json.loads(Path("experiments/shuffle_keyframe13/sim3_gpu.json").read_text())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m["root"] = td
            data = {}
            for obj in m["objects"]:
                obj["mesh_npz"] = "case.npz"
                data[obj["vertices_key"]] = np.eye(3)
                data[obj["faces_key"]] = [[0,1,2]]
            np.savez(root/"case.npz", **data)
            path = root/"scene.json"
            path.write_text(json.dumps(m))
            _, _, _, moving, D = read_scene(path)
            self.assertEqual(moving, ["held_cards", "base_cards"])
            self.assertAlmostEqual(D, np.sqrt(3))

    def test_acceptance(self):
        m = dict(gpu=dict(min_mask_iou=.6, max_mask_drop=.03), contacts=[{}],
                 image=dict(target_masks={"a":"a", "b":"b"}))
        r = dict(smoke=False, initial_iou={"a":.9, "b":.7}, final_iou={"a":.9, "b":.8})
        contact = [dict(ok=True)]
        self.assertTrue(passes(m, r, {}, contact, {}))
        self.assertFalse(passes(m, r, {"ab":1}, contact, {}))
        self.assertFalse(passes(m, r, {}, [], {}))
        self.assertFalse(passes(m, r, {}, [dict(ok=False)], {}))
        self.assertFalse(passes(m, r, {}, contact, {"ab":.01}))
        self.assertFalse(passes(m, dict(r, smoke=True), {}, contact, {}))
        r["final_iou"]["a"] = .85
        self.assertFalse(passes(m, r, {}, contact, {}))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class TorchTests(unittest.TestCase):
    def test_field(self):
        import torch
        from optimize_sim3 import pose, apply, distance
        axis = torch.linspace(-1, 1, 9)
        z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
        grid = (x, -torch.ones(3), torch.ones(3))
        for angle in (0., .7):
            q = torch.tensor([.2, -.4, .1, 0., 0., angle, np.log(2.)], dtype=torch.float32,
                             requires_grad=True)
            T = pose(q, torch.tensor([.4, 0., .5]))
            world = apply(torch.tensor([[.2, .1, -.3], [-.3, .2, .1]]), T).detach()
            d = distance(world, T, grid)
            torch.testing.assert_close(d, torch.tensor([.4, -.6]))
            d.sum().backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            self.assertGreater(q.grad.norm().item(), 0)

    def test_projection(self):
        import torch
        from optimize_sim3 import clip_coords
        p = clip_coords(torch.tensor([[1., 1., 2.]]), {"size":[640,480], "focal":240})
        torch.testing.assert_close(p[0,:2]/p[0,3], torch.tensor([.375,.5]))
