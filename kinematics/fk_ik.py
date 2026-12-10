import numpy as np
import mujoco


class FiveBarKinematics:
    """Analytical FK and IK for the planar X-Z five-bar parallel manipulator."""

    def __init__(
        self,
        A1=(-0.1, 0.6),
        A2=(0.1, 0.6),
        L1a=0.20,
        L1b=0.20,
        L2a=0.25,
        L2b=0.25,
        signs=(1.0, 1.0),
        offsets=(-np.pi / 2, -np.pi / 2),
    ):
        self.A1 = np.asarray(A1, dtype=float)
        self.A2 = np.asarray(A2, dtype=float)
        self.L1a = float(L1a)
        self.L1b = float(L1b)
        self.L2a = float(L2a)
        self.L2b = float(L2b)
        self.signs = np.asarray(signs, dtype=float)
        self.offsets = np.asarray(offsets, dtype=float)

    def mujoco_to_world(self, theta1: float, theta2: float) -> tuple[float, float]:
        phi1 = self.signs[0] * theta1 + self.offsets[0]
        phi2 = self.signs[1] * theta2 + self.offsets[1]
        return float(phi1), float(phi2)

    def world_to_mujoco(self, phi1: float, phi2: float) -> tuple[float, float]:
        theta1 = self.signs[0] * (phi1 - self.offsets[0])
        theta2 = self.signs[1] * (phi2 - self.offsets[1])
        # Wrap to [-pi, pi]
        theta1 = (theta1 + np.pi) % (2 * np.pi) - np.pi
        theta2 = (theta2 + np.pi) % (2 * np.pi) - np.pi
        return float(theta1), float(theta2)

    def forward_kinematics(self, theta1: float, theta2: float, downward: bool = True):
        """Returns end-effector (x, z) or None if links cannot close."""
        phi1, phi2 = self.mujoco_to_world(theta1, theta2)

        B1 = self.A1 + np.array([self.L1a * np.cos(phi1), self.L1a * np.sin(phi1)])
        B2 = self.A2 + np.array([self.L1b * np.cos(phi2), self.L1b * np.sin(phi2)])

        diff = B2 - B1
        d = np.linalg.norm(diff)

        if d < 1e-9 or d > (self.L2a + self.L2b) or d < abs(self.L2a - self.L2b):
            return None

        a = (self.L2a**2 - self.L2b**2 + d**2) / (2.0 * d)
        h = np.sqrt(max(0.0, self.L2a**2 - a**2))

        M = B1 + (a / d) * diff
        perp = np.array([diff[1], -diff[0]]) / d  # points downward (-Z) when B1 is left of B2

        P = M + h * perp if downward else M - h * perp
        return P

    def inverse_kinematics(self, x: float, z: float, elbow_out: bool = True):
        """Returns actuated MuJoCo angles (theta1, theta2) or None if unreachable."""
        P = np.array([x, z], dtype=float)

        # Left branch (A1 -> B1 -> P)
        v1 = P - self.A1
        r1 = np.linalg.norm(v1)
        if r1 < abs(self.L1a - self.L2a) or r1 > (self.L1a + self.L2a):
            return None

        alpha1 = np.arctan2(v1[1], v1[0])
        cos_b1 = np.clip((self.L1a**2 + r1**2 - self.L2a**2) / (2.0 * self.L1a * r1), -1.0, 1.0)
        beta1 = np.arccos(cos_b1)
        phi1 = (alpha1 - beta1) if elbow_out else (alpha1 + beta1)

        # Right branch (A2 -> B2 -> P)
        v2 = P - self.A2
        r2 = np.linalg.norm(v2)
        if r2 < abs(self.L1b - self.L2b) or r2 > (self.L1b + self.L2b):
            return None

        alpha2 = np.arctan2(v2[1], v2[0])
        cos_b2 = np.clip((self.L1b**2 + r2**2 - self.L2b**2) / (2.0 * self.L1b * r2), -1.0, 1.0)
        beta2 = np.arccos(cos_b2)
        phi2 = (alpha2 + beta2) if elbow_out else (alpha2 - beta2)

        return self.world_to_mujoco(phi1, phi2)


def calibrate_from_mujoco(model: mujoco.MjModel, data: mujoco.MjData,
                          left_joint: str, right_joint: str,
                          left_distal_body: str, right_distal_body: str) -> FiveBarKinematics:
    """Auto-detects zero-angle offsets and hinge axis signs from fivebar.xml."""
    kin = FiveBarKinematics()
    j1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, left_joint)
    j2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, right_joint)
    b1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, left_distal_body)
    b2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, right_distal_body)

    # Zero-pose elbow positions give offsets phi_0
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)
    B1_0 = data.xpos[b1_id, [0, 2]]
    B2_0 = data.xpos[b2_id, [0, 2]]
    phi1_0 = np.arctan2(B1_0[1] - kin.A1[1], B1_0[0] - kin.A1[0])
    phi2_0 = np.arctan2(B2_0[1] - kin.A2[1], B2_0[0] - kin.A2[0])

    # Small +0.05 rad perturbation gives hinge signs s_i
    eps = 0.05
    data.qpos[model.jnt_qposadr[j1_id]] = eps
    data.qpos[model.jnt_qposadr[j2_id]] = eps
    mujoco.mj_forward(model, data)
    B1_p = data.xpos[b1_id, [0, 2]]
    B2_p = data.xpos[b2_id, [0, 2]]
    dphi1 = np.arctan2(B1_p[1] - kin.A1[1], B1_p[0] - kin.A1[0]) - phi1_0
    dphi2 = np.arctan2(B2_p[1] - kin.A2[1], B2_p[0] - kin.A2[0]) - phi2_0

    kin.offsets = np.array([phi1_0, phi2_0])
    kin.signs = np.array([np.sign(dphi1), np.sign(dphi2)])
    return kin


if __name__ == "__main__":
    # Self-consistency check on a singularity-free circular path (Task 2 preview)
    kin = FiveBarKinematics()
    center = np.array([0.0, 0.28])
    radius = 0.06
    angles = np.linspace(0, 2 * np.pi, 100)

    max_err = 0.0
    for t in angles:
        target = center + radius * np.array([np.cos(t), np.sin(t)])
        sol = kin.inverse_kinematics(target[0], target[1])
        assert sol is not None, f"Unreachable point: {target}"
        recovered = kin.forward_kinematics(*sol)
        max_err = max(max_err, np.linalg.norm(target - recovered))

    print(f"Round-trip FK(IK(P)) max error across circle: {max_err:.2e} m")