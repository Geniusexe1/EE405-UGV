"""Train the IQL policy offline on the teleoperation demos.

Usage:
    cd ~/ros2_ws/src/manipulation_experiment
    python3 train_iql.py                 # train on all episodes, save iql/results/models/actor.pth
    python3 train_iql.py --val 2         # hold out the last 2 episodes and report how well the
                                         # policy predicts their actions (sanity check, no saving)
    python3 train_iql.py --iters 30000

Hyperparameters match run_iql.py (the actor architecture must match for loading there).
Transitions are (s_{t-1}, a_t, s_t, r_t) - see FileReplayBuffer._load_episode for why this differs
from iql/utils.py ReplayBuffer.
"""
import argparse
import glob
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "iql"))
from IQL import IQL                      # noqa: E402
from utils import ReplayBuffer, extract_episode_idx, set_seed_everywhere   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, "teleoperation_dataset", "jetrover-pickup-cube")
MODEL_DIR = os.path.join(HERE, "iql", "results", "models")

EXPECTILE, TEMPERATURE, TAU, DISCOUNT = 0.7, 3.0, 0.005, 0.99   # same as run_iql.py
GRIPPER_UPWEIGHT = 10.0          # sample gripper open/close decisions this many times more often


class FileReplayBuffer(ReplayBuffer):
    """ReplayBuffer built from an explicit list of episode files (no on-disk cache, so it can never
    silently load stale data)."""

    def __init__(self, files):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = None
        self.action_dim = None
        self._all_episodes = [self._load_episode(f) for f in files]
        self._prepare_training_data()
        # Flat GPU copies for fast, vectorised sampling (same distribution as ReplayBuffer.sample:
        # uniform episode, then uniform step within that episode)
        cat = lambda k: torch.as_tensor(np.concatenate([e[k] for e in self._all_episodes]), device=self.device)
        self._S, self._A, self._S1 = cat("observation"), cat("action"), cat("next_observation")
        self._R = cat("reward").reshape(-1, 1)
        self._ND = (1.0 - cat("done")).reshape(-1, 1)
        # Sampling weights: episode-uniform like ReplayBuffer.sample (1/len per step), and the rare
        # gripper-change decisions (open<->close, ~15 of ~440 steps) GRIPPER_UPWEIGHT x more often,
        # otherwise the actor never outputs "close" (it averages the decision away).
        lens = np.asarray(self._all_episode_lens, dtype=np.float64)
        w = np.concatenate([np.full(int(n), 1.0 / n) for n in lens])
        S, A = self._S.cpu().numpy(), self._A.cpu().numpy()
        change = (A[:, 4] > 0.5) != (S[:, 5] > 0.5)
        w[change] *= GRIPPER_UPWEIGHT
        self.n_gripper_changes = int(change.sum())
        self._w = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=self.device)

    def sample(self, batch_size):
        i = torch.multinomial(self._w, batch_size, replacement=True)
        return self._S[i], self._A[i], self._S1[i], self._R[i], self._ND[i]

    @staticmethod
    def _load_episode(path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        ep = {k: [] for k in ("observation", "action", "next_observation", "reward", "done")}
        # The recorder stores each action together with the observation AFTER it was executed:
        # data[t] = (s_t, a_t, r_t) with s_t = result of a_t; data[0] is the reset state (its action
        # is a dummy zero). So the transition for action a_t is (s_{t-1}, a_t, s_t, r_t).
        # (iql/utils.py ReplayBuffer pairs data[t].state with data[t].action, i.e. one step late:
        # the policy then never sees the state in which the gripper should close.)
        for t in range(1, len(data)):
            prev, cur = data[t - 1], data[t]
            ep["observation"].append(prev["observation"]["state"])
            ep["action"].append(cur["action"])
            ep["next_observation"].append(cur["observation"]["state"])
            ep["reward"].append(cur["reward"])
            ep["done"].append(0.0)
        return {k: np.array(v, dtype=np.float32) for k, v in ep.items()}


class MeanLogger:
    """Minimal stand-in for iql/log.py Logger: keeps running means of the logged values."""

    def __init__(self):
        self.vals = defaultdict(list)

    def log(self, key, value, step, n=1):
        # keep tensors on the GPU; converting every value would sync the GPU each iteration
        self.vals[key].append(value.detach() if torch.is_tensor(value) else torch.tensor(float(value)))

    def flush(self):
        out = {k.split("/")[-1]: float(torch.stack([x.float().cpu() if x.device.type != "cpu" else x.float()
                                                    for x in v]).mean()) for k, v in self.vals.items()}
        self.vals.clear()
        return out


def evaluate(policy, files):
    """How well the actor reproduces the demonstrated actions on the given episodes."""
    S, A = [], []
    for f in files:
        ep = FileReplayBuffer._load_episode(f)
        S.append(ep["observation"])
        A.append(ep["action"])
    S, A = np.concatenate(S), np.concatenate(A)
    with torch.no_grad():
        P = policy.actor(torch.FloatTensor(S).to(next(policy.actor.parameters()).device)).cpu().numpy()
    move = np.abs(A[:, :4]).max(axis=1) > 1e-6           # steps where the demo moved (not gripper-only)
    dom = np.abs(A[move, :4]).argmax(axis=1)              # dominant move axis of the demo
    rows = np.arange(len(dom))
    same_axis = (np.abs(P[move, :4]).argmax(axis=1) == dom).mean()
    same_sign = (np.sign(P[move, :4][rows, dom]) == np.sign(A[move, :4][rows, dom])).mean()
    grip_acc = ((P[:, 4] > 0.5) == (A[:, 4] > 0.5)).mean()
    change = (A[:, 4] > 0.5) != (S[:, 5] > 0.5)          # the demo opened/closed the gripper here
    grip_decisions = ((P[change, 4] > 0.5) == (A[change, 4] > 0.5)).mean() if change.any() else float("nan")
    return dict(n=len(S), mse_move=float(((P[:, :4] - A[:, :4]) ** 2).mean()), grip_decisions=float(grip_decisions),
                same_axis=float(same_axis), same_direction=float(same_sign), gripper_acc=float(grip_acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val", type=int, default=0, help="hold out the last N episodes (no model saved)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed_everywhere(args.seed)

    files = sorted(glob.glob(os.path.join(DATASET_DIR, "*.pkl")), key=extract_episode_idx)
    train_files = files[:-args.val] if args.val else files
    val_files = files[-args.val:] if args.val else []
    print(f"Train episodes: {[extract_episode_idx(f) for f in train_files]}")
    if val_files:
        print(f"Validation episodes: {[extract_episode_idx(f) for f in val_files]}")

    buf = FileReplayBuffer(train_files)
    print(f"Gripper open/close decisions in training data: {buf.n_gripper_changes} (sampled x{GRIPPER_UPWEIGHT:g})")
    policy = IQL(state_dim=buf.state_dim, action_dim=buf.action_dim, expectile=EXPECTILE,
                 discount=DISCOUNT, tau=TAU, temperature=TEMPERATURE)

    # Baseline for comparison: always predicting the mean training action
    mean_a = np.concatenate([e["action"] for e in buf._all_episodes]).mean(axis=0)

    log = MeanLogger()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        policy.train(buf, batch_size=args.batch, logger=log)
        if it % 2000 == 0 or it == args.iters:
            m = log.flush()
            msg = (f"it {it:6d} | {time.time() - t0:5.0f}s | actor {m['actor_loss']:.4f} "
                   f"critic {m['critic_loss']:.3f} V {m['v']:.1f} Q {m['q1']:.1f} adv {m['adv']:+.2f}")
            tr = evaluate(policy, train_files)
            msg += (f" | train: axis {tr['same_axis']:.2f} dir {tr['same_direction']:.2f} grip {tr['gripper_acc']:.2f}"
                    f" grip-decisions {tr['grip_decisions']:.2f}")
            if val_files:
                va = evaluate(policy, val_files)
                msg += f" | VAL: axis {va['same_axis']:.2f} dir {va['same_direction']:.2f} grip {va['gripper_acc']:.2f}"
            print(msg, flush=True)

    if val_files:
        va = evaluate(policy, val_files)
        S_val = np.concatenate([FileReplayBuffer._load_episode(f)["action"] for f in val_files])
        base_mse = float(((S_val[:, :4] - mean_a[:4]) ** 2).mean())
        print(f"\nValidation move-MSE {va['mse_move']:.4f} vs. mean-action baseline {base_mse:.4f}")
        print("(--val run: model not saved)")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    policy.save(MODEL_DIR)
    out = os.path.join(MODEL_DIR, "actor.pth")
    torch.save(policy.actor.state_dict(), out)
    print(f"\nSaved {out} (+ full checkpoints *_s{policy.total_it}.pth in {MODEL_DIR})")


if __name__ == "__main__":
    main()
