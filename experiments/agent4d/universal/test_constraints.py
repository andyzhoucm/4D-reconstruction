import unittest
import numpy as np
from layers import shell
from constraints import filtered_centers,separate
from collision_screen import vertices

class MeshTests(unittest.TestCase):
    def test_bad_observation(self):
        x=filtered_centers([[1,None],[1,1],[4,1],[1,1],[1,1]])
        np.testing.assert_allclose(x,1.)
    def test_stack(self):
        m=np.zeros((17,21),bool);m[1:-1,1:-1]=True
        z=np.zeros(m.shape,'f')
        rgb=np.zeros((*m.shape,3),'uint8')
        objects=[(j,j,shell(m,z,rgb,rgb,np.ones_like(z)*(j+1))) for j in [2,0,1]]
        shifts,gap=separate(objects,m.shape)
        self.assertAlmostEqual(gap,.25)
        self.assertAlmostEqual(shifts[0],0)
        self.assertAlmostEqual(shifts[2],3.5)
        for _,_,parts in objects:
            front,back,side=parts
            grid=vertices(m,side[0][:,2])
            self.assertTrue((grid[2,2,1]>grid[2,2,0]))
            np.testing.assert_allclose(side[0],np.vstack([front[0],back[0]]))
if __name__=='__main__':unittest.main()
