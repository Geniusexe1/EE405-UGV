import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from scipy.optimize import least_squares
from .utils.kinematics_utils import get_urdf
from jaxlie import SO3

#####

def forward_kinematics(
    q: np.ndarray, 
    target: str,
) -> np.ndarray:
    """
    Compute the forward kinematics for the robotic arm.
    Args:
        q (np.ndarray): Joint angles (1D array of size 5) in radian.
        target (str): Target frame to compute the pose for. Options are:
                      'j1', 'j2', 'j3', 'j4', 'j5', 'cam', 'tcp'.
                      Default is 'j1'.
    Returns:
        jnp.ndarray: 4x4 transformation matrix of the target frame.
    """

    ######
    ## TODO : Implement Forward Kinematics using the robot's URDF parameters.
    ## You can refer to the URDF parameters defined in get_urdf() function in utils/kinematics_utils.py.
    urdf = get_urdf()
    pose = jnp.asarray(urdf["T_base"])
    joint_transforms = (
        "T_base_joint_1", "T_joint1_joint_2", "T_joint2_joint_3",
        "T_joint3_joint_4", "T_joint4_joint_5",
    )
    targets = ("j1", "j2", "j3", "j4", "j5")
    if target not in (*targets, "cam", "tcp"):
        raise ValueError(f"Unknown target frame: {target}")

    for i, (static_key, frame) in enumerate(zip(joint_transforms, targets)):
        axis = urdf[f"Axis_joint_{i + 1}"]
        x, y, z = axis
        K = jnp.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        rotation = jnp.eye(3) + jnp.sin(q[i]) * K + (1. - jnp.cos(q[i])) * (K @ K)
        joint_motion = jnp.eye(4).at[:3, :3].set(rotation)
        pose = pose @ jnp.asarray(urdf[static_key]) @ joint_motion
        if frame == target:
            return pose
        if frame == "j4" and target == "cam":
            return pose @ jnp.asarray(urdf["T_joint4_cam_offset"])

    if target == "tcp":
        pose = pose @ jnp.asarray(urdf["T_joint5_TCP_offset"])

    #####

    return pose

def inverse_kinematics(
    q: np.ndarray, 
    T_target: np.ndarray,
    rot_weight: float = 1.0
) -> dict | None:
    """
    Compute the inverse kinematics for the robotic arm.
    Args:
        q (np.ndarray): Initial joint angles (1D array of size 5) in radian.
        T_target (np.ndarray): 4x4 transformation matrix of the target end-effector pose (tcp).
        rot_weight (float): Weight of the orientation error in the residual.
                            0.0 solves for position only (the 5-DoF arm cannot reach
                            every orientation), 1.0 weights position and rotation equally.
    
        Returns:
            dict | None: A dictionary containing the solution joint angles and position error, or None if failed.
                {
                    "sol": np.ndarray,  # Solution joint angles (1D array of size 5) in radian or None if failed
                    "pos_error": float  # Position error in meters or None if failed
                }
    """

    #####
    ## TODO : Implement Inverse Kinematics using numerical optimization.
    ## You may use jax.jacfwd, scipy.optimize.least_squares and forward_kinematics function for this purpose.
    ## When the optimization fails, return None.
    ## (Optional) Refer to jax.jit function to speed up the repeated computation.

    pos_error : float = None
    ik_solution : np.ndarray = None

    target_matrix = jnp.asarray(T_target)

    if not hasattr(inverse_kinematics, "_error_functions"):
        def err_fn(angles, goal, w):
            current = forward_kinematics(angles, target="tcp")
            position_error = goal[:3, 3] - current[:3, 3]
            rotation_error = (
                SO3.from_matrix(current[:3, :3]).inverse()
                @ SO3.from_matrix(goal[:3, :3])
            ).log()
            return jnp.concatenate((position_error, w * rotation_error))

        inverse_kinematics._error_functions = (
            jax.jit(err_fn), jax.jit(jax.jacfwd(err_fn, argnums=0))
        )
    error, jacobian = inverse_kinematics._error_functions
    w = jnp.float32(rot_weight)
    bounds = (np.full(5, -2.09), np.full(5, 2.09))
    initial = np.clip(np.asarray(q[:5], dtype=float), bounds[0], bounds[1])
    starts = [initial]
    rng = np.random.default_rng(12345)
    starts.extend(rng.uniform(bounds[0], bounds[1], size=(18, 5)))
    best = None
    for start in starts:
        solution = least_squares(
            lambda angles: np.asarray(error(angles, target_matrix, w)), start,
            jac=lambda angles: np.asarray(jacobian(angles, target_matrix, w)),
            bounds=bounds, max_nfev=150,
            ftol=1e-11, xtol=1e-11, gtol=1e-11,
        )
        residual = np.asarray(error(solution.x, target_matrix, w))
        if best is None or np.linalg.norm(residual) < best[0]:
            best = (np.linalg.norm(residual), solution.x, np.linalg.norm(residual[:3]))
        if np.linalg.norm(residual) < 1e-5:
            break
    if best is None or best[0] > 1e-3:
        return None
    ik_solution = best[1]
    pos_error = float(best[2])

    #####

    result = {}
    result["sol"] = ik_solution
    result["pos_error"] = pos_error

    return result


def _tcp_pos_and_approach(q):
    T = forward_kinematics(q, target="tcp")
    return T[:3, 3], T[:3, 2]

_pos_jac = jax.jit(jax.jacfwd(lambda q: _tcp_pos_and_approach(q)[0]))


def _tilt_cost(q, a_des):
    a = _tcp_pos_and_approach(q)[1]
    return jnp.sum((a - a_des) ** 2)

_tilt_grad = jax.jit(jax.grad(_tilt_cost))


def nullspace_tilt_step(q: np.ndarray, approach_dir: np.ndarray, max_step: float = 0.05) -> np.ndarray:
    """Move joints 1-4 inside the null space of the TCP position (gripper stays where it is) so the
    gripper's pointing direction (TCP z-axis) turns toward approach_dir.

    For a fixed gripper position, shoulder and both elbows are redundant (3 joints, 2 planar DOF).
    This step uses that redundancy, so all three joints move together. The step is capped at
    max_step [rad] (largest single-joint change) to avoid jumps; joint 5 (wrist roll) is untouched.
    Returns the new joint angles (call position-only IK afterwards to remove first-order drift).
    """
    q = np.asarray(q, dtype=np.float32)
    J = np.asarray(_pos_jac(q))[:, :4]                       # 3x4 position Jacobian of joints 1-4
    N = np.eye(4) - np.linalg.pinv(J, rcond=1e-4) @ J        # null-space projector
    g = np.asarray(_tilt_grad(q, jnp.asarray(approach_dir, dtype=jnp.float32)))[:4]
    dq = -N @ g
    m = np.max(np.abs(dq))
    if m < 1e-9:
        return q
    # Newton-like length: cost ~ |g|^2-scale; cap by max_step
    dq *= min(max_step / m, 1.0)
    q_new = q.copy()
    q_new[:4] += dq.astype(np.float32)
    # accept only if it actually reduces the tilt error
    if float(_tilt_cost(q_new, approach_dir)) >= float(_tilt_cost(q, approach_dir)):
        return q
    return q_new
