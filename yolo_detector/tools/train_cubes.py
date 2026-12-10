#!/usr/bin/env python3
"""Fine-tune the cube detector on the arena set (tools/make_synthetic_arena.py) + the team's 45 phone images.

    python3 train_cubes.py [--epochs 30] [--batch 8] [--name arena_v1]

Starts from checkpoints/best.pt (team model, YOLOv8s-pose, classes 0 Blue 1 Green 2 Red, 4 keypoints).
No rotation / flip / perspective augmentation: the keypoint order is defined on screen (leftmost corner first,
then clockwise), so rotating an image would make its labels wrong.
Needs the GPU and ~3 GB of RAM to itself: stop navigation / mission / ollama first.
Result: ~/datasets/ee405_cubes/runs/<name>/weights/best.pt. Compare with tools/eval_arena.py before deploying.
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--name', default='arena_v1')
    ap.add_argument('--rect', action='store_true', help='rectangular batches (640x384 for the robot frames): ~40 %% faster, no mosaic')
    ap.add_argument('--base', default=os.path.expanduser('~/ros2_ws/src/yolo_detector/checkpoints/best.pt'))
    ap.add_argument('--data', default=os.path.expanduser('~/datasets/ee405_cubes/cubes.yaml'))
    a = ap.parse_args()
    m = YOLO(a.base)
    m.train(data=a.data, epochs=a.epochs, imgsz=640, batch=a.batch, workers=3, device=0, amp=True, rect=a.rect,
            project=os.path.expanduser('~/datasets/ee405_cubes/runs'), name=a.name, exist_ok=True,
            optimizer='AdamW', lr0=0.0008, lrf=0.1, cos_lr=True, warmup_epochs=1.0, weight_decay=0.0005,
            degrees=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.3, mixup=0.0,
            scale=0.25, translate=0.05, hsv_h=0.01, hsv_s=0.4, hsv_v=0.4, erasing=0.0, close_mosaic=5,
            patience=0, plots=False, verbose=False, save_period=2)


if __name__ == '__main__':
    main()
