from common import *

angles = {
    "front": (0, 0),
    "rear": (180, 0),
    "left": (-90, 0),
    "top": (0, 90),
    "right": (90, 0),
    "front_diagonal": (-45, 32),
    "bottom": (0, -90),
    "rear_diagonal": (135, -32),
}
rotations = Rotation.from_euler("yx", list(angles.values()), degrees=True).as_matrix()


def normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    return unit(
        np.stack(
            [
                np.bincount(f.ravel(), np.repeat(cross[:, i], 3), minlength=len(p))
                for i in range(3)
            ],
            axis=1,
        )
    )
