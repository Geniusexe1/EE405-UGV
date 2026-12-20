# manipulation_experiment

Earlier lab work on the arm, before the final demo:

- `manipulation/kinematics.py`: our forward and inverse kinematics for the 5-DOF arm (`run_fk.py`, `run_ik.py`, `eval_fk.py`, `eval_ik.py`).
- `manipulation/grasping.py`, `run_grasp.py`: ArUco marker detection and IK grasping.
- `run_iql.py`, `train_iql.py`, `jetrover_gym/`, `iql/`: offline reinforcement learning (IQL) for a top-down grasp, trained on teleoperation data (`collect_teleoperation_data.py`, `teleop_gui.py`).
- `resources/jetrover_description/`: the vendor JetRover URDF and meshes (vendor license).

This is not a colcon package; run the scripts directly. Results and settings are in [`SUBMISSION_NOTES.md`](SUBMISSION_NOTES.md).
