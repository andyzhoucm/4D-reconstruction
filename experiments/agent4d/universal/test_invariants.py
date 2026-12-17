"""Run with PYTHONPATH set to a compiled common01 runtime and the repository."""
import unittest
import numpy as np
from geometry import surface
from layers import shell,raster
from reconstruct import orientable

class Invariants(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((48,64),bool)
        self.m[8:40,11:53]=True
        self.im=np.zeros((48,64,3),np.uint8)
        self.z=np.ones_like(self.m,'f')
    def test_depth_scale_invariance(self):
        z=self.z+np.indices(self.z.shape)[0]/96
        a=surface(self.m,z,1.)
        b=surface(self.m,z*3.,3.)
        np.testing.assert_allclose(a,b,atol=1e-4)
    def test_boundary_outlier(self):
        self.z[8,11:53]=100.
        depth=surface(self.m,self.z,1.)
        self.assertLess(abs(depth).max(),1.)
    def test_occlusion_order(self):
        def make(z,color):
            a=self.im+color
            return shell(self.m,self.z*z,a,a,2.)
        near,far=make(-3,70),make(4,150)
        for parts in [near+far,far+near]:
            im,ids,z=raster(parts,center=(32,24,0),size=(64,48))
            np.testing.assert_array_equal(ids>0,self.m)
            self.assertTrue((im[self.m]==70).all())
            self.assertTrue((z[self.m]==-3).all())
    def test_watertight_with_aperture(self):
        self.m[16:32,22:39]=False
        self.m[7,10]=True
        m=orientable(self.m)
        front,back,side=shell(m,self.z,self.im,self.im,2.)
        faces=np.vstack([front[1],back[1]+len(front[0]),side[1]])
        edges=np.vstack([faces[:,[a,b]] for a,b in [(0,1),(1,2),(2,0)]])
        directed=set(map(tuple,edges))
        self.assertEqual(len(directed),len(edges))
        self.assertTrue(all((b,a) in directed for a,b in directed))
        self.assertFalse(m[20,25])

if __name__=='__main__':unittest.main()
