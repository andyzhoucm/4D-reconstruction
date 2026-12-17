# Agent4D latest result handoff

Authoritative full results remain on the server at `/root/agent4d_results/03_scene_composition/take03/common01/`. Large videos, inputs, meshes and caches are intentionally excluded from GitHub.

Server working-tree commit used for these results: `2062ddbfc3f78a0da166f0fad98494e490ea8f5e`.

## Full videos

| scene | frames | fps | sha256 |
|---|---:|---:|---|
| blocks | 279 | 24 | `25d64db5d538a73734bbfb27eda5752db154b13488bd127fa8e1295d74ad9a76` |
| cups | 191 | 24 | `039f55bad46f77185a8fca646af22740b41edf97cde0c048d7160cae828a6148` |
| shuffle | 217 | 24 | `75cd1e74ac81b0ff6405690b4352990b8e010947bb792d06b93fc87010f226f4` |

These are the complete `take03/common01` outputs. `seams01/shuffle.mp4` is only a diagnostic clip and must not be used as the result.

Next experiments must create `take04` and preserve `take03`. Priority issues are block depth/order, cup early-frame rigid lock, reflective right card and gripper mask gaps. Pouring-drink is deferred.
