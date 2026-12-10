import numpy as np

# Robot dimensions (meters) from models/fivebar.xml
BASE_HEIGHT = 0.6
BASE = 0.1
L1 = 0.2
L2 = 0.25
DISTAL_DX = 0.1
DISTAL_DZ = -0.2291287847  # -sqrt(0.25^2 - 0.1^2)


def Ty(theta: float) -> np.ndarray:
    """Homogeneous rotation around the Y-axis."""
    return np.array([
        [np.cos(theta), 0, np.sin(theta), 0],
        [0, 1, 0, 0],
        [-np.sin(theta), 0, np.cos(theta), 0],
        [0, 0, 0, 1],
    ])


def T(x: float, y: float, z: float) -> np.ndarray:
    """Homogeneous translation."""
    return np.array([
        [1, 0, 0, x],
        [0, 1, 0, y],
        [0, 0, 1, z],
        [0, 0, 0, 1],
    ])


def FK(q, return_passive: bool = False):
    """Analytical Forward Kinematics using 4x4 homogeneous transforms."""
    theta_L, theta_R = float(q[0]), float(q[1])

    # Elbow positions in base frame (x, z)
    left_elbow = np.array([-BASE - L1 * np.sin(theta_L), -L1 * np.cos(theta_L)])
    right_elbow = np.array([BASE - L1 * np.sin(theta_R), -L1 * np.cos(theta_R)])

    delta = right_elbow - left_elbow
    D = np.linalg.norm(delta)
    if D > 2 * L2 or D < 1e-10:
        raise ValueError("No valid end-effector position (links cannot close).")

    # Circle-circle intersection
    midpoint = (left_elbow + right_elbow) / 2.0
    h = np.sqrt(max(0.0, L2**2 - (D / 2.0) ** 2))
    perpendicular = np.array([-delta[1] / D, delta[0] / D])

    point1 = midpoint + h * perpendicular
    point2 = midpoint - h * perpendicular
    end_effector = point1 if point1[1] < point2[1] else point2

    # Relative passive elbow joint angles (matching MuJoCo joint_left/right_elbow)
    phi_L = (
        np.arctan2(end_effector[0] - left_elbow[0], end_effector[1] - left_elbow[1])
        - np.arctan2(DISTAL_DX, DISTAL_DZ)
        - theta_L
    )
    phi_R = (
        np.arctan2(end_effector[0] - right_elbow[0], end_effector[1] - right_elbow[1])
        - np.arctan2(-DISTAL_DX, DISTAL_DZ)
        - theta_R
    )

    # Branch transformations from world frame to tip_left / tip_right
    T_L = (
        T(0, 0, BASE_HEIGHT)
        @ T(-BASE, 0, 0)
        @ Ty(theta_L)
        @ T(0, 0, -L1)
        @ Ty(phi_L)
        @ T(DISTAL_DX, 0, DISTAL_DZ)
    )
    T_R = (
        T(0, 0, BASE_HEIGHT)
        @ T(BASE, 0, 0)
        @ Ty(theta_R)
        @ T(0, 0, -L1)
        @ Ty(phi_R)
        @ T(-DISTAL_DX, 0, DISTAL_DZ)
    )

    pos_L = (T_L @ np.array([0, 0, 0, 1]))[:3]
    pos_R = (T_R @ np.array([0, 0, 0, 1]))[:3]
    assert np.linalg.norm(pos_L - pos_R) < 1e-9, f"Loop closure mismatch: {pos_L} vs {pos_R}"

    if return_passive:
        return pos_L, np.array([phi_L, phi_R])
    return pos_L


def IK(x: float, z: float, elbow_out: bool = True) -> np.ndarray:
    """Analytical Inverse Kinematics returning actuated [theta_L, theta_R] (rad)."""
    dz = z - BASE_HEIGHT

    # Left branch: A1 = (-BASE, BASE_HEIGHT)
    dx_L = x - (-BASE)
    r_L = np.hypot(dx_L, dz)
    if r_L < abs(L1 - L2) or r_L > (L1 + L2):
        raise ValueError(f"Target ({x:.3f}, {z:.3f}) out of left branch reach.")
    alpha_L = np.arctan2(dz, dx_L)
    beta_L = np.arccos(np.clip((L1**2 + r_L**2 - L2**2) / (2 * L1 * r_L), -1.0, 1.0))
    world_L = (alpha_L - beta_L) if elbow_out else (alpha_L + beta_L)
    theta_L = -(world_L + np.pi / 2.0)

    # Right branch: A2 = (+BASE, BASE_HEIGHT)
    dx_R = x - BASE
    r_R = np.hypot(dx_R, dz)
    if r_R < abs(L1 - L2) or r_R > (L1 + L2):
        raise ValueError(f"Target ({x:.3f}, {z:.3f}) out of right branch reach.")
    alpha_R = np.arctan2(dz, dx_R)
    beta_R = np.arccos(np.clip((L1**2 + r_R**2 - L2**2) / (2 * L1 * r_R), -1.0, 1.0))
    world_R = (alpha_R + beta_R) if elbow_out else (alpha_R - beta_R)
    theta_R = -(world_R + np.pi / 2.0)

    # Wrap to [-pi, pi]
    theta_L = (theta_L + np.pi) % (2 * np.pi) - np.pi
    theta_R = (theta_R + np.pi) % (2 * np.pi) - np.pi
    return np.array([theta_L, theta_R])


if __name__ == "__main__":
    for q_test in ([0.0, 0.0], [0.5, -0.5], [0.2, -0.6], [-0.1, -0.4]):
        pos, passive = FK(q_test, return_passive=True)
        q_rec = IK(pos[0], pos[2])
        err = np.linalg.norm(np.array(q_test) - q_rec)
        print(f"q={q_test} -> EE={np.round(pos, 4)} | passive={np.round(passive, 4)} | IK err={err:.2e} rad")