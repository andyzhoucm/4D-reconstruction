# Take04 depth and visibility experiments

Server base a29eb59. The files touched by d9eecdf are identical at that base. The local preservation branch retains the original commit. No new Qwen calls were made.

All media, model inputs, per-frame rasters, geometry and checksums remain on the server under take04/banana_depth_XdEJEE. summary.json identifies the 13 runs. Each case directory contains STATUS, decisions.jsonl, a full 12 fps movie, the matching take03 comparison and SHA256SUMS. Rejected videos may carry the provisional diagnostic overlay from rendering. STATUS is authoritative.

## Interpretation

- fruit2/0094 passed the reconstructed scene tests. Three usable profiles constrain a closed seeded surface and seven procedural leaves. Rotations use leaf detections when present. F53–80 is an inferred swing conditioned on reappearance. The mesh is rigid and the screen is a moving planar occluder. The result does not establish the actual hidden path or metric depth. sweep.py checks the enclosing screen rectangle against the complete fruit mesh using Blender BVH and bounds the intervals for interpolated centers, angles and screen depth. check.py validates a connected oriented volume, every frame ID, visibility against independent fruit depth, hidden frames and the board raster. The minimum bound is reported in model units.
- elastic/0080 fixes projected occlusion, uses bidirectional flow residuals and preserves the shared pre-cut surface. The mesh is compressed behind the visible skin. Surface tests exclude two isolated unused vertices in the original whole-fruit asset. refined.py narrows broad-phase overlaps for linearly interpolated triangles. The blade clearance and large volume loss preclude a credible cutting simulation. Previous Boolean cuts produced transient disconnected fragments. No banana candidate is accepted.
- bag2/0057 and cards2/shuffle03 build closed pixel-cell shells with separately labeled faces, backs and walls. Adjacent warped frames supply support. Front coverage is conditional on the retained matte. The reverse test does not establish true interior geometry. The temporal topology and continuous physical contacts are unverified. Neither shell is accepted.
- The first bag retained green backing in the loop. The first berry had inward faces. Earlier banana runs failed intersection, winding or component checks. release/0094 was superseded after improving reappearance velocity.

## Reproduction

Use an empty sibling under take04 and the agent4d Python environment. Set PYTHONDONTWRITEBYTECODE=1, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Set PYTHONPATH to take04/novel01/long02, take04/novel01, take04 and the server project. Additional libraries are trimesh 5.2.5, manifold3d 4.0.0 and networkx. Use Blender 4.5.18 for mathutils BVH scripts.

Run inputs.py only in an empty sibling. It reads motion_uhRx1d input caches. Rename 0080/pose.json to input_pose.json. Copy berry.npy and the 0094/screen numbered masks from motion_uhRx1d. Run cards_input.py. For nested candidates copy only their input files into the matching nested case directory, and rebase absolute RGB and mask paths in tracks.json or local.json to the fresh directory. Run each candidate from its own parent, where layers.py and compare.py reside. Keep the archived candidate scripts as supplied. The generation helpers record earlier variants and are not required for replay.

For fruit2 run berry.py, compare.py 0094, Blender in background with sweep.py, then check.py. For elastic run banana.py without arguments first, check smoke.json, then run banana.py full, compare.py 0080, Blender with bvh.py, surface.py and refined.py. Shell scripts take 0057 or shuffle03 as their sole argument. Run compare.py with the same case ID. Only use report.py and hash.sh on a complete fresh experiment tree. Never rerun into the archived output directories.
