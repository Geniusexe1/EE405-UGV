# yolo_detector

YOLOv8-pose cube detector: each cube is found with a colour class and four keypoints on its top face.

## Run

```bash
ros2 launch yolo_detector pose_estimation.launch.py
```

Publishes the cube list on `/yolo_detector/cubes` (colour, confidence, position, orientation). Do not start the
vendor depth-camera launch at the same time: navigation already opens the camera.

## Models (`checkpoints/`)

| File | Description |
|---|---|
| `best_arena_v1.pt` | Default. Fine-tuned for 10 epochs on 1,462 synthetic arena views plus 45 phone photos |
| `best.pt` | The original team model, trained on phone photos only |
| `camera_calibration.npz` | Intrinsics of the wrist camera (640 × 360) |

On 26 held-out real robot frames the fine-tuned model found 12 of 13 cubes with the correct colour (7 of 13 before)
and no longer detects the red button as a cube.

## Tools (`tools/`)

| Script | Purpose |
|---|---|
| `make_synthetic_arena.py` | Renders cubes with the robot's real camera geometry onto real arena frames (exact keypoint labels) |
| `autolabel_frames.py` | Auto-labels frames from phone video |
| `train_cubes.py` | Training entry point |
| `eval_arena.py` | Exam on real robot frames (reproduces the table above) |
| `check_keypoints.py` | Visual check of keypoint labels |

`YOLO_assignment.ipynb` is the original lab notebook.
