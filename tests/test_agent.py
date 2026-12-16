import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import numpy as np
from agent.controller import Controller
from agent.tools import Offline
from agent.data import read,demo
from agent.policy import Policy


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.frames = demo(self.root)
        self.cfg = read("agent/config.json")
        self.cfg.update(objects=["blue","red"],span=4,seeds=[0])
        self.ctrl = Controller(self.frames,self.cfg,self.root,Offline(),"rule")

    def test_rollback(self):
        with redirect_stdout(io.StringIO()):
            rows = self.ctrl.run()
        self.assertEqual(list(rows),list(range(9)))
        self.assertEqual(rows[4]["source"],"SAM3D")
        self.assertEqual(rows[8]["source"],"L4GM")
        actions = [x[-1] for x in self.ctrl.history]
        self.assertIn("ROLLBACK",actions)
        self.assertIn("REPLACE:blue",actions)
        self.assertIn("RECONSTRUCT",actions)

    def test_rejection_never_committed(self):
        self.cfg["max_align_attempts"]=1
        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            self.ctrl.run()
        self.assertFalse(self.ctrl.timeline)

    def test_budget(self):
        self.cfg["max_candidates"]=1
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError,"budget"):
            self.ctrl.run()

    def test_vlm_selects_and_can_abstain(self):
        self.ctrl.policy.mode = "vlm"
        with patch.object(Policy,"request",return_value={"ranking":["6","2"]}), redirect_stdout(io.StringIO()):
            self.assertEqual(self.ctrl.references(0,"blue"),[0,6,2])
        with patch.object(Policy,"request",return_value={"ranking":[]}), redirect_stdout(io.StringIO()):
            self.assertEqual(self.ctrl.references(0,"red"),[0])

    def test_invalid_tool(self):
        self.ctrl.policy.mode = "vlm"
        with patch.object(Policy,"request",return_value={"action":"DELETE"}), self.assertRaises(ValueError):
            self.ctrl.policy.ask("pick",{},[],["CONTINUE","ROLLBACK"],"ROLLBACK")

    def test_vlm_protocol(self):
        policy = Policy("vlm",lambda *a,**k:None,1)
        answer = {"choices":[{"message":{"content":json.dumps({"action":"ROLLBACK"})}}]}
        with patch.dict("os.environ",{"AGENT_MODEL":"offline"}), patch("urllib.request.urlopen",
                   return_value=io.BytesIO(json.dumps(answer).encode())) as call:
            from agent.data import rgb
            result = policy.ask("test",{},[("frame",rgb(self.frames[0]["rgb"]))],
                                ["ROLLBACK","CONTINUE"],"CONTINUE")
            self.assertEqual(result,"ROLLBACK")
            req = json.loads(call.call_args.args[0].data)
            self.assertIn("data:image/jpeg",str(req))
            with self.assertRaisesRegex(RuntimeError,"budget"):
                policy.request({},[])

    def test_dense_cloud_camera_fit(self):
        from agent.geometry import fit, move
        # A large nonzero camera offset exposes float32 centroid drift.
        x = np.random.default_rng(41).normal(0, 0.04, (200000, 3)).astype(np.float32)
        y = 0.5*x + np.array([0.1, -0.3, 2.7], dtype=np.float32)
        np.testing.assert_allclose(move(x, fit(x, y)), y, atol=1e-6, rtol=1e-6)

    def test_geometry(self):
        from agent.geometry import fit,move,transfer,register
        x = np.random.default_rng(23).normal(size=(200,3))
        R = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
        y = 2*x@R.T+[2,4,1]
        T = fit(x,y)
        np.testing.assert_allclose(move(x,T),y,atol=1e-6)
        g = np.zeros((len(x),14))
        g[:,:3],g[:,4:7],g[:,7]=x,.5,1
        out = transfer(g,T)
        np.testing.assert_allclose(out[:,:3],y,atol=1e-6)
        np.testing.assert_allclose(out[:,4:7],1)
        np.testing.assert_allclose(np.abs(out[:,7]),np.sqrt(.5))
        z = x*1.2+3
        np.testing.assert_allclose(move(x,register(x,z)),z,atol=1e-6)

    def test_rerank_same_candidates_without_generation(self):
        with redirect_stdout(io.StringIO()):
            first = self.ctrl.candidates(0,"blue",0)
            self.ctrl.policy.mode="vlm"
            with patch.object(Policy,"request",return_value={"ranking":["0","1","2"]}):
                second = self.ctrl.candidates(0,"blue",0,first)
        self.assertEqual(self.ctrl.counts["sam"],1)
        self.assertEqual(set(c["id"] for c in first),set(c["id"] for c in second))
        self.assertNotEqual(first[0]["id"],second[0]["id"])
