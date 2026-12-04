"""GUI teleoperation for collecting demonstrations (same data format as collect_teleoperation_data.py).

Usage (robot controller, depth camera and pose_estimation launch must be running):
    cd ~/ros2_ws/src/manipulation_experiment
    python3 teleop_gui.py

Every move is sent through JetRoverManipulationEnv.step(), so the recorded actions are the same
5-D EE-delta actions the RL policy uses: [dx, dy, dz, d_wrist, gripper] (scaled to [-1, 1]).
The step-size sliders only change the magnitude of those actions (fine vs. coarse moves).

Keyboard (window focused): a/d forward/back, j/l left/right, w/s up/down, u/i wrist,
space gripper, m save demo + reset, r discard + reset.
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from collect_teleoperation_data import PickleLogger, get_new_episode_idx

TASK_NAME = "jetrover-pickup-cube"
FILENAME_TEMPLATE = "{task_name}_episode_{ep_idx}.pkl"


class TeleopController:
    """Owns the env and the logger. All env calls happen in one worker thread."""

    def __init__(self, env, demo_dir, on_update):
        self.env = env
        self.demo_dir = demo_dir
        self.on_update = on_update          # called (from the worker thread) with a status dict
        self.is_closed = False
        self.steps = 0
        self.last_obs = None
        self.last_reward = 0.0
        self.logger = PickleLogger(filename=self._next_filename())
        self.cmds = queue.Queue(maxsize=1)  # drop clicks while the arm is still moving
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ----- called from the GUI thread -----
    def submit(self, cmd):
        try:
            self.cmds.put_nowait(cmd)
            return True
        except queue.Full:
            return False

    def start(self):
        self.thread.start()
        self.submit(("reset",))

    # ----- worker thread -----
    def _next_filename(self):
        idx = get_new_episode_idx(self.demo_dir)
        return os.path.join(self.demo_dir, FILENAME_TEMPLATE.format(task_name=TASK_NAME, ep_idx=idx))

    def _run(self):
        while True:
            cmd = self.cmds.get()
            if cmd[0] == "quit":
                return
            try:
                msg = self._handle(cmd)
            except Exception as e:  # keep the GUI alive on errors
                msg = f"Error: {e}"
            self.on_update(self._status(msg))

    def _handle(self, cmd):
        kind = cmd[0]
        if kind == "reset":
            self.logger.make_new_rollout(filename=self._next_filename())
            self.env.reset()
            self.is_closed = False
            action = np.array([0, 0, 0, 0, 0], dtype=np.float32)
            obs, _, _, _, _ = self.env.step(action)
            self.logger(obs, action, 0.0, 0, 0, None)
            self.last_obs, self.last_reward, self.steps = obs, 0.0, 0
            return "Reset done - new episode started"
        if kind == "save":
            if self.steps < 1:
                return "Nothing to save yet (no moves in this episode)"
            saved, n_steps = self.logger.filename, self.steps
            self.logger.save()
            self._handle(("reset",))
            return f"Saved {os.path.basename(saved)} ({n_steps} steps) - robot reset"
        if kind == "discard":
            self._handle(("reset",))
            return "Episode discarded - robot reset"
        if kind == "gripper":
            self.is_closed = not self.is_closed
            action = np.array([0, 0, 0, 0, float(self.is_closed)], dtype=np.float32)
            ok = self._step(action)
            if not ok:
                self.is_closed = not self.is_closed
            return f"Gripper {'closed' if self.is_closed else 'open'}" if ok else "Gripper command failed"
        if kind == "move":
            _, dxyz_m, dwrist = cmd
            action = np.zeros(5, dtype=np.float32)
            action[:3] = np.asarray(dxyz_m, dtype=np.float32) / self.env._pos_scale
            action[3] = dwrist
            action = np.clip(action, -1.0, 1.0)
            action[4] = float(self.is_closed)
            ok = self._step(action)
            return "Moved" if ok else "Move refused (out of reach / IK failed / too large joint jump)"
        return f"Unknown command {kind}"

    def _step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_obs, self.last_reward = obs, reward
        if info["action_success"]:
            self.logger(obs, action, reward, 0, 0, None)
            self.steps += 1
            return True
        return False

    def _status(self, msg):
        st = None if self.last_obs is None else np.asarray(self.last_obs["state"])
        return dict(msg=msg, state=st, reward=self.last_reward, steps=self.steps,
                    closed=self.is_closed, file=os.path.basename(self.logger.filename))


class TeleopGUI:
    def __init__(self, root, controller):
        self.root = root
        self.ctl = controller
        self.updates = queue.Queue()
        root.title("JetRover Teleop - demo collection")

        self.pos_step_mm = tk.DoubleVar(value=10.0)
        self.wrist_step = tk.DoubleVar(value=0.5)

        pad = dict(padx=4, pady=4)
        self.status = ttk.Label(root, text="Connecting / resetting robot...", foreground="blue",
                                wraplength=460)
        self.status.grid(row=0, column=0, columnspan=2, sticky="w", **pad)

        # --- move pad (top view: forward is up) ---
        mv = ttk.LabelFrame(root, text="Move gripper")
        mv.grid(row=1, column=0, sticky="nsew", **pad)
        b = lambda t, d: ttk.Button(mv, text=t, width=10, command=lambda: self.move(d))
        b("Forward (a)", (1, 0, 0)).grid(row=0, column=1, **pad)
        b("Left (j)", (0, 1, 0)).grid(row=1, column=0, **pad)
        b("Right (l)", (0, -1, 0)).grid(row=1, column=2, **pad)
        b("Back (d)", (-1, 0, 0)).grid(row=2, column=1, **pad)
        b("Up (w)", (0, 0, 1)).grid(row=0, column=3, **pad)
        b("Down (s)", (0, 0, -1)).grid(row=2, column=3, **pad)
        ttk.Button(mv, text="Wrist ⟲ (u)", width=10, command=lambda: self.wrist(1)).grid(row=3, column=0, **pad)
        ttk.Button(mv, text="Wrist ⟳ (i)", width=10, command=lambda: self.wrist(-1)).grid(row=3, column=2, **pad)
        self.grip_btn = ttk.Button(mv, text="Close gripper (space)", command=self.gripper)
        self.grip_btn.grid(row=4, column=0, columnspan=4, sticky="ew", **pad)

        # --- step sizes ---
        sz = ttk.LabelFrame(root, text="Step size")
        sz.grid(row=2, column=0, sticky="ew", **pad)
        ttk.Label(sz, text="Position [mm]").grid(row=0, column=0, sticky="w")
        tk.Scale(sz, from_=2, to=40, resolution=1, orient="horizontal", length=220,
                 variable=self.pos_step_mm).grid(row=0, column=1)
        ttk.Label(sz, text="Wrist [x0.5 rad]").grid(row=1, column=0, sticky="w")
        tk.Scale(sz, from_=0.05, to=1.0, resolution=0.05, orient="horizontal", length=220,
                 variable=self.wrist_step).grid(row=1, column=1)

        # --- episode ---
        ep = ttk.LabelFrame(root, text="Episode")
        ep.grid(row=3, column=0, sticky="ew", **pad)
        ttk.Button(ep, text="Save demo + reset (m)", command=lambda: self.send(("save",))).grid(row=0, column=0, **pad)
        ttk.Button(ep, text="Discard + reset (r)", command=lambda: self.send(("discard",))).grid(row=0, column=1, **pad)

        # --- live info ---
        info = ttk.LabelFrame(root, text="State")
        info.grid(row=1, column=1, rowspan=3, sticky="nsew", **pad)
        self.info = tk.Label(info, justify="left", font=("Monospace", 10), anchor="nw", text="-")
        self.info.pack(fill="both", expand=True)

        keymap = {"a": lambda: self.move((1, 0, 0)), "d": lambda: self.move((-1, 0, 0)),
                  "j": lambda: self.move((0, 1, 0)), "l": lambda: self.move((0, -1, 0)),
                  "w": lambda: self.move((0, 0, 1)), "s": lambda: self.move((0, 0, -1)),
                  "u": lambda: self.wrist(1), "i": lambda: self.wrist(-1),
                  "space": self.gripper, "m": lambda: self.send(("save",)),
                  "r": lambda: self.send(("discard",))}
        for k, f in keymap.items():
            root.bind(f"<{k}>" if k == "space" else k, lambda e, f=f: f())

        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.after(100, self.poll)

    # GUI actions
    def send(self, cmd):
        if not self.ctl.submit(cmd):
            self.status.config(text="Busy - wait for the current move to finish", foreground="orange")
        else:
            self.status.config(text="Moving...", foreground="blue")

    def move(self, direction):
        step = self.pos_step_mm.get() / 1000.0
        self.send(("move", tuple(step * d for d in direction), 0.0))

    def wrist(self, sign):
        self.send(("move", (0.0, 0.0, 0.0), sign * self.wrist_step.get()))

    def gripper(self):
        self.send(("gripper",))

    def quit(self):
        self.ctl.submit(("quit",))
        self.root.destroy()

    # worker -> GUI
    def push_update(self, upd):
        self.updates.put(upd)

    def poll(self):
        while not self.updates.empty():
            u = self.updates.get()
            bad = u["msg"].startswith(("Move refused", "Error", "Gripper command failed", "Nothing"))
            self.status.config(text=u["msg"], foreground="red" if bad else "green")
            self.grip_btn.config(text="Open gripper (space)" if u["closed"] else "Close gripper (space)")
            s = u["state"]
            if s is not None:
                f = lambda v: " ".join(f"{x:+.3f}" for x in v)
                self.info.config(text=(
                    f"Episode file : {u['file']}\n"
                    f"Steps logged : {u['steps']}\n"
                    f"Reward       : {u['reward']:.3f}\n\n"
                    f"Gripper xyz  : {f(s[0:3])}\n"
                    f"Wrist [rad]  : {s[4]:+.3f}\n"
                    f"Gripper      : {'CLOSED' if s[5] > 0.5 else 'open'}\n\n"
                    f"Cube xyz     : {f(s[6:9])}\n"
                    f"Cube - grip  : {f(s[10:13])}\n"
                    f"Cube known   : {bool(s[13])}   visible: {bool(s[14])}\n"
                    f"Grasped      : {bool(s[15])}"))
        self.root.after(100, self.poll)


def main():
    # Create the env (and its ROS node) in the main thread; it is then used only by the worker thread.
    from jetrover_gym.manipulation_env import JetRoverManipulationEnv
    env = JetRoverManipulationEnv(debug=False)

    demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teleoperation_dataset", TASK_NAME)
    os.makedirs(demo_dir, exist_ok=True)

    root = tk.Tk()
    gui_ref = {}
    ctl = TeleopController(env, demo_dir, on_update=lambda u: gui_ref["gui"].push_update(u))
    gui_ref["gui"] = TeleopGUI(root, ctl)
    ctl.start()
    root.mainloop()


if __name__ == "__main__":
    main()
