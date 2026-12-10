"""Auto-label cube frames for YOLOv8-pose (team's phone-video labeller from `ee405 yolo.zip`, 2026-11,
generalised: any source folder, YOLO-pose txt output, nothing is deleted).

    python3 autolabel_frames.py <src_dir> <out_dir> [--drop a.jpg b.jpg ...] [--stride N]

Per cube: HSV colour mask -> bbox; k-means on brightness splits the visible faces; the top face is picked
(brightest face for the overhead video vid1_*, highest face in the image otherwise); a quadrilateral fitted
to it gives the 4 keypoints in the order left, right, top, bottom (what yolo_pose.py expects).
Any image with a cube that fails the geometric checks is skipped, so no doubtful label gets in.
Output: <out_dir>/images/*.jpg, <out_dir>/labels/*.txt (class cx cy w h + 4x(x y v), normalised),
<out_dir>/review/*.jpg (overlays to look at).
"""
import cv2, glob, json, os, shutil, sys
import numpy as np

KP = ['left', 'right', 'top', 'bottom']
# OpenCV hue is 0-179. Red cubes sit at ~175; brown wooden desks at 6-8, so no low-hue red band.
CLASSES = {
    'Red_Cube':   [((165, 110, 60), (179, 255, 255)), ((0, 110, 60), (2, 255, 255))],
    'Green_Cube': [((40, 90, 40), (85, 255, 255))],
    'Blue_Cube':  [((88, 110, 60), (115, 255, 255))],
}
DRAW = {'Red_Cube': (0, 0, 255), 'Green_Cube': (0, 200, 0), 'Blue_Cube': (255, 150, 0)}
MIN_AREA = 250


def color_mask(hsv, ranges):
    m = sum(cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in ranges)
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def faces(hsv, cube):
    """Split the cube into faces by brightness (k-means on V). Returns (mask, meanV) list."""
    ys, xs = np.nonzero(cube)
    v = hsv[ys, xs, 2].astype(np.float32).reshape(-1, 1)
    _, lab, ctr = cv2.kmeans(v, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                             5, cv2.KMEANS_PP_CENTERS)
    out, total = [], len(ys)
    for k in range(3):
        m = np.zeros_like(cube)
        m[ys[lab[:, 0] == k], xs[lab[:, 0] == k]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2: continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] > 0.12 * total:
            out.append(((cc == i).astype(np.uint8), float(ctr[k, 0])))
    return out


def quad(face):
    cs, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.2, 40):          # loosen until the hull is a quadrilateral
        q = cv2.approxPolyDP(hull, eps * peri, True)
        if len(q) <= 4: break
    return q.reshape(-1, 2) if len(q) == 4 else None


def order(q):
    """Leftmost corner first, then clockwise on screen -> returns [left, right, top, bottom]."""
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]  # ascending angle = clockwise (y down)
    q = np.roll(q, -int(q[:, 0].argmin()), axis=0)
    return [q[0], q[2], q[1], q[3]]


def sane(q, face, cube):
    """A top face should project to a near-parallelogram that fills its face region."""
    s = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(s) < 6: return False
    if not (0.55 < s[0] / s[2] < 1.8 and 0.55 < s[1] / s[3] < 1.8): return False
    qa = cv2.contourArea(q.astype(np.float32))
    return 0.8 < qa / face.sum() < 1.3 and 0.2 < qa / cube.sum() < 0.95


def label_image(im, name):
    """(annotations, ok, overlay). annotation = (class index, bbox xywh px, [(x, y, v) x4])."""
    H, W = im.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV)
    anns, ok, vis = [], True, im.copy()
    for cid, (cname, ranges) in enumerate(CLASSES.items()):
        n, lab, st, _ = cv2.connectedComponentsWithStats(color_mask(hsv, ranges))
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if a < MIN_AREA or max(w, h) / min(w, h) > 2.2:
                continue                                   # specks, flat desk edges
            if x <= 1 or y <= 1 or x + w >= W - 2 or y + h >= H - 2:
                ok = False                                 # cube cut by the frame edge: unlabelled partial cube
                continue
            cube = (lab == j).astype(np.uint8)
            fs = faces(hsv, cube)
            if not fs:
                ok = False
                continue
            if name.startswith('vid1'):                    # camera looks straight down: top face is the lit one
                face = max(fs, key=lambda t: t[1])[0]
            else:                                          # camera upright and oblique: top face is highest
                face = min(fs, key=lambda t: np.nonzero(t[0])[0].mean())[0]
            q = quad(face)
            if q is None or not sane(q, face, cube):
                ok = False
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 0), 4)
                continue
            pts = order(q)
            anns.append((cid, (int(x), int(y), int(w), int(h)), [(float(p[0]), float(p[1]), 2) for p in pts]))
            cv2.rectangle(vis, (x, y), (x + w, y + h), DRAW[cname], 2)
            cv2.polylines(vis, [q.reshape(-1, 1, 2)], True, (255, 255, 255), 1)
            for k, p in zip('LRTB', pts):
                cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 255, 255), -1)
                cv2.putText(vis, k, (int(p[0]) + 6, int(p[1]) - 4), 0, 0.7, (0, 0, 0), 2)
    return anns, ok, vis


def write_label(path, anns, W, H):
    with open(path, 'w') as f:
        for cid, (x, y, w, h), kps in anns:
            row = [cid, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H]
            for px, py, v in kps:
                row += [px / W, py / H, v]
            f.write(' '.join(f'{v:.6f}' if isinstance(v, float) else str(v) for v in row) + '\n')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--drop', nargs='*', default=[])
    ap.add_argument('--stride', type=int, default=1)
    a = ap.parse_args()
    for d in ('images', 'labels', 'review'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, '**', '*.jpg'), recursive=True))[::a.stride]
    kept = cubes = 0
    for f in files:
        name = os.path.basename(f)
        im = cv2.imread(f)
        if im is None or name in a.drop:
            continue
        anns, ok, vis = label_image(im, name)
        if not ok or not anns:
            continue
        H, W = im.shape[:2]
        shutil.copy(f, os.path.join(a.out, 'images', name))
        write_label(os.path.join(a.out, 'labels', name[:-4] + '.txt'), anns, W, H)
        cv2.imwrite(os.path.join(a.out, 'review', name), vis)
        kept += 1
        cubes += len(anns)
    print(f'{kept} of {len(files)} images labelled, {cubes} cubes -> {a.out}')


if __name__ == '__main__':
    main()
