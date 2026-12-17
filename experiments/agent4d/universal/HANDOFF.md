# Agent4D take04 handoff

Use experiments/agent4d/universal on main. The previous take04/contact_xc6lCo and depth_XdEJEE scripts are historical scene-specific experiments. Do not import their manual event frames or masks into the universal pipeline. The server's preserve/d9eecdf is retained and the precision and LPIPS changes are already present.

## Latest batch

Server project /root/projects/4D-reconstruction. Results under /root/agent4d_results/03_scene_composition/take04/batch_txPBQJ/. The six full 12 fps videos are in videos/. Use recovery/ID/trial for corrected checks, original ID/trial for cached model outputs and ID/rgb for raw input. STATE reports job execution only. See examples/batch for names and explicit object lists. Only the original plus three reconstructed views go in the viewing folder. Keep comparisons and diagnostics separate.

## Lessons

- A moving operator or a stationary occluder can score above the subject. Specify all required objects including the board and swinging clay separately. Only include the knife for cutting. Inspect subject.json and candidate evidence. A missing candidate cannot be recovered by a prompt.
- Subject selection uses Qwen once per new input. Existing decisions.jsonl can contain valid ID lists in alternate JSON formats. Validate IDs, order and duplicates using cached_selection.py before any new request. An API budget exception can mean a local parser rejection. Use absolute paths for Blender.
- Multi-anchor SAM2 and RAFT help retain briefly visible parts. completion.py estimates tool-covered gaps using aligned observations. Inferred pixels are not measurements. False fills, hidden trajectories and temporal identity still need review.
- Diagnostic coverage on memory annotations does not penalize extra objects. Zero BVH hits do not verify physical contact or swept collisions. Never promote without occlusion, geometry, collision, BVH and full-sequence acceptance.

## Running a new batch

Only for new authorized inputs. Source /root/agent4d_data/scripts/env.sh privately. Use the agent4d interpreter, configured SAM2 and MoGe environments, TORCH_HOME pointing to the existing RAFT cache and BLENDER_BIN pointing to Blender. Use a fresh take04 subdirectory with sequences.txt and targets.json. Run acquire_batch.py from that directory, then publish_batch.py with its absolute path. recover_batch.py uses original cached features and requires a fresh recovery directory. summarize_batch.py reads finished batches. Never overwrite original results or commit media, inputs, secrets or model caches.
