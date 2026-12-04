"""Repair demonstrations recorded before the 2026-11-27 perception fixes.

Old episodes have (a) cube positions from unreliable PnP depth (often cm..dm off, sometimes garbage
when the cube was at the image edge) and (b) a grasp flag that never fired (wrong threshold).
This script rebuilds the cube-related state and the rewards from what was logged:

  1. Joint angles are recovered from the logged EE position + pitch + wrist (IK, seeded with the
     previous step, so the arm configuration stays continuous) -> camera pose via FK.
  2. For steps where the cube was visible, the direction camera -> logged cube is intersected with
     the cube's top-face plane (FLOOR_Z + CUBE_SIZE), as the env now does. Estimates far from the
     episode median (garbage views) are rejected and the last good estimate is carried instead.
  3. Grasp = gripper closed while the cube was between the fingers at closing time; while grasped
     the cube moves with the EE (same as the env).
  4. cube - EE, flags and rewards (env._compute_reward) are recomputed.

Limitation: the logged cube centre (not the top-face centre) is used for the ray direction, which
adds up to ~1 cm error. Cube yaw (state[9]) is left as logged (it is unreliable either way).

Usage:
    python3 repair_dataset.py            # report only, changes nothing
    python3 repair_dataset.py --write    # back up originals to teleoperation_dataset/backup_original/
                                         # and overwrite the episodes with repaired versions
"""
import copy
import glob
import os
import pickle
import shutil
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from manipulation.kinematics import forward_kinematics
from manipulation.utils.kinematics_utils import pulse2angle
from jetrover_gym.utils import T_to_xyz_rpy
import jetrover_gym.manipulation_env as E

TASK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teleoperation_dataset", "jetrover-pickup-cube")
BACKUP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teleoperation_dataset", "backup_original")
OUTLIER_M = 0.03        # plane estimates farther than this from the episode median are rejected
MIN_CAM_DIST = 0.12     # views closer than this are not trusted
GRASP_DIST = 0.04       # cube centre within this of the EE when the gripper closes -> grasped


def _fit_residual(q4, wrist, target):
    q = jnp.append(q4, wrist)
    p, rpy = T_to_xyz_rpy(forward_kinematics(q, 'tcp'))
    return jnp.concatenate([p, rpy[1:2]]) - target

_fit_res = jax.jit(_fit_residual)
_fit_jac = jax.jit(jax.jacfwd(_fit_residual))


def recover_joints(state, q_seed):
    """Joint angles reproducing the logged EE position, pitch and wrist angle (compiled, analytic Jacobian)."""
    wrist = jnp.float32(state[4])
    target = jnp.asarray(np.append(state[0:3], state[3]), dtype=jnp.float32)
    sol = least_squares(lambda x: np.asarray(_fit_res(x, wrist, target), dtype=float),
                        np.asarray(q_seed[:4], dtype=float),
                        jac=lambda x: np.asarray(_fit_jac(x, wrist, target), dtype=float),
                        bounds=(-2.09, 2.09), xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=100)
    q = np.append(sol.x, state[4]).astype(np.float32)
    return q, float(np.max(np.abs(sol.fun)))


def plane_estimate(T_cam, cube_logged):
    o = T_cam[:3, 3]
    d = cube_logged - o
    dist = np.linalg.norm(d)
    ray = d / dist
    if ray[2] >= -0.1 or dist < MIN_CAM_DIST:
        return None
    top_z = E.FLOOR_Z + E.CUBE_SIZE
    face = o + ray * (top_z - o[2]) / ray[2]
    return face - np.array([0.0, 0.0, E.CUBE_SIZE / 2])


def repair_episode(data):
    S = np.array([x['observation']['state'] for x in data], dtype=np.float64)
    n = len(S)

    # 1) joints + camera pose per step
    q = pulse2angle(E.INIT_JOINT_PULSE).astype(np.float32)
    T_cams, max_fk_err = [], 0.0
    for s in S:
        q, err = recover_joints(s, q)
        max_fk_err = max(max_fk_err, err)
        T_cams.append(np.asarray(forward_kinematics(q, 'cam'), dtype=np.float64))

    # 2) raw plane estimates for visible, not-yet-closed steps
    closed = S[:, 5] > E.GRIPPER_THRESOLD
    raw = [None] * n
    for i in range(n):
        if S[i, 14] > 0.5 and S[i, 13] > 0.5 and not closed[i]:
            raw[i] = plane_estimate(T_cams[i], S[i, 6:9])
    good = [r for r in raw if r is not None]
    median = np.median(np.array(good), axis=0) if good else None

    # 3) sequential state rebuild (mimics the env: last good estimate, grasp, cube moves with EE)
    new_states, rewards = [], []
    cube, known, grasped = np.zeros(3), False, False
    n_rejected = 0
    dist_at_close = None
    for i in range(n):
        s = S[i].copy()
        ee = s[0:3]
        visible = False
        if raw[i] is not None:
            if np.linalg.norm(raw[i] - median) <= OUTLIER_M:
                cube, known, visible = raw[i], True, True
            else:
                n_rejected += 1
        if not closed[i]:
            grasped = False
        elif not grasped and (i == 0 or not closed[i - 1]):   # the step where the gripper closed
            dist_at_close = float(np.linalg.norm(cube - ee)) if known else None
            grasped = known and dist_at_close < GRASP_DIST
        if grasped and known:
            cube = ee.copy()
        s[6:9] = cube if known else 0.0
        s[10:13] = (cube - ee) if known else 0.0
        s[13], s[14], s[15] = float(known), float(visible), float(grasped)
        new_states.append(s.astype(np.float32))
        r, success = E.JetRoverManipulationEnv._compute_reward(None, s, True)
        rewards.append(0.0 if i == 0 else r)    # step 0 is the reset step, logged with reward 0

    new = copy.deepcopy(data)
    for i, x in enumerate(new):
        x['observation']['state'] = new_states[i]
        x['reward'] = rewards[i]
        x['metadata'] = {'repaired': 'repair_dataset.py 2026-11-27 (floor-plane cube, grasp, reward)'}

    S2 = np.array(new_states)
    close_idx = np.where(closed)[0]
    info = dict(steps=n, fk_err=max_fk_err, n_good=len(good), n_rejected=n_rejected,
                median=median, old_cube0=S[0, 6:9],
                dist_at_close=dist_at_close,
                grasped=bool(S2[:, 15].max() > 0.5),
                success=any(E.JetRoverManipulationEnv._compute_reward(None, s, True)[1] for s in S2),
                old_return=float(sum(x['reward'] for x in data)), new_return=float(sum(rewards)))
    return new, info


def main():
    write = "--write" in sys.argv
    files = sorted(glob.glob(os.path.join(TASK_DIR, "*.pkl")), key=lambda f: int(f.split('_')[-1][:-4]))
    results = []
    for f in files:
        with open(f, "rb") as fh:
            data = pickle.load(fh)
        if data and isinstance(data[0].get('metadata'), dict) and data[0]['metadata'].get('repaired'):
            print(f"{os.path.basename(f)}: already repaired, skipped")
            continue
        new, info = repair_episode(data)
        results.append((f, new))
        m = info['median']
        print(f"{os.path.basename(f):38s} steps={info['steps']:3d} fk_err={info['fk_err']:.1e} "
              f"views ok/rejected={info['n_good']:2d}/{info['n_rejected']:2d} "
              f"cube={'-' if m is None else np.round(m, 3)} "
              f"|cube-EE| at close={'-' if info['dist_at_close'] is None else round(float(info['dist_at_close']), 3)} "
              f"grasped={info['grasped']} success={info['success']} "
              f"return {info['old_return']:.1f} -> {info['new_return']:.1f}")
    if write and results:
        os.makedirs(BACKUP_DIR, exist_ok=True)
        for f, new in results:
            shutil.copy2(f, os.path.join(BACKUP_DIR, os.path.basename(f)))
            with open(f, "wb") as fh:
                pickle.dump(new, fh)
        print(f"\nWrote {len(results)} repaired episodes. Originals backed up in {BACKUP_DIR}")
    elif results:
        print("\nReport only. Run with --write to apply.")


if __name__ == "__main__":
    main()
