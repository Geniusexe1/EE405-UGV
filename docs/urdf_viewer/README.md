# 3D viewer

An interactive browser page that loads the robot's real URDF and meshes
(`manipulation_experiment/resources/jetrover_description`) and animates twelve before/after scenes of problems we
solved. It produced every animation in [RESULTS.md](../RESULTS.md) and in the final presentation.

## Open it

From this folder run `serve.bat` (Windows) or `./serve.sh`, then open
<http://localhost:8899/docs/urdf_viewer/index.html>. The script serves the repository root so the page can reach the
URDF. three.js and urdf-loader load from a CDN, so an internet connection is needed.

Keys: `1`–`9`, `0`, `-`, `=` select scenes 1–12; `B` / `A` toggle before/after; `Space` plays or pauses;
`R` resets the camera; `T` switches theme. Drag to orbit, scroll to zoom.

## Scenes

| # | Scene | Data |
|---|---|---|
| 1 | Rear lidar occlusion vs rear depth camera | measured fields of view; ranges illustrative |
| 2 | Speed cap and axis alignment | measured speeds |
| 3 | Narrow passage: align, then creep | gap geometry illustrative |
| 4 | Docking by ICP | measured accuracy; scan geometry illustrative |
| 5 | Joint-3 droop and compensation | offset measured; fingertip error from forward kinematics |
| 6 | Insertion: tilted vs level | box and cube dimensions measured; lean illustrative |
| 7 | Arm calibration | the real `arm_calib.yaml` points |
| 8 | Look poses of the ruler check | real recorded joint angles; hit pattern illustrative |
| 9 | Capture on the move | real arena map and zone poses; route illustrative |
| 10 | Full mission | real arena map and zone poses; motions illustrative |
| 11 | Wrist orientation bug | measured error range |
| 12 | Holonomic vs differential motion | measured speeds; corridor illustrative |

URL parameters: `scene=N`, `mode=before|after`, `theme=dark|light`, `clean=1` (no UI), `still=1` (frozen frame for
screenshots). `render_stills.py` and `render_clips.py` (Python Playwright) regenerate the PNG stills and GIF clips
while the server is running.
