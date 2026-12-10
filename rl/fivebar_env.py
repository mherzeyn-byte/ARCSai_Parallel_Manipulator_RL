import os
import sys
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

try:
    from kinematics.fk import FK, IK
    HAS_ANALYTICAL_IK = True
except ImportError:
    HAS_ANALYTICAL_IK = False


class FiveBarReachEnv(gym.Env):
    """Task 3 Gymnasium environment for planar 5-bar manipulator target reaching."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        xml_path: str = "models/fivebar.xml",
        frame_skip: int = 5,
        max_steps: int = 250,
        max_torque: float = 5.0,
        success_thresh: float = 0.005,
        randomize_start: bool = True,
        render_mode: str | None = None,
    ):
        super().__init__()
        if not os.path.isabs(xml_path):
            xml_path = os.path.join(PROJECT_ROOT, xml_path)

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.max_torque = float(max_torque)
        self.success_thresh = float(success_thresh)
        self.randomize_start = randomize_start
        self.render_mode = render_mode

        # Cache MuJoCo indices
        self.q_lb = int(self.model.joint("joint_left_base").qposadr.item())
        self.q_le = int(self.model.joint("joint_left_elbow").qposadr.item())
        self.q_rb = int(self.model.joint("joint_right_base").qposadr.item())
        self.q_re = int(self.model.joint("joint_right_elbow").qposadr.item())

        self.v_lb = int(self.model.joint("joint_left_base").dofadr.item())
        self.v_rb = int(self.model.joint("joint_right_base").dofadr.item())

        self.act_l = self.model.actuator("motor_left").id
        self.act_r = self.model.actuator("motor_right").id
        self.tip_l = self.model.site("tip_left").id
        self.tip_r = self.model.site("tip_right").id

        # Robot geometry for workspace validation
        self.base_l = np.array([-0.10, 0.60], dtype=np.float64)
        self.base_r = np.array([0.10, 0.60], dtype=np.float64)
        self.min_reach = 0.11  # > |L2 - L1| = 0.05 m (avoids folded singularities)
        self.max_reach = 0.41  # < L1 + L2 = 0.45 m (avoids extended singularities)

        # Action space: normalized motor torques [-1, 1]^2 -> [-5, 5] Nm
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # 10D Observation: [qL, qR, qdL, qdR, xEE, zEE, xT, zT, dx, dz]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        self.target_pos = np.array([0.0, 0.27], dtype=np.float64)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0

        # Lazy offscreen renderer for evaluation GIFs
        self._renderer = None
        self._cam = None
        self._trail = deque(maxlen=90)

    def _is_valid_workspace_point(self, pt: np.ndarray) -> bool:
        d_l = np.linalg.norm(pt - self.base_l)
        d_r = np.linalg.norm(pt - self.base_r)
        return (
            self.min_reach <= d_l <= self.max_reach
            and self.min_reach <= d_r <= self.max_reach
            and 0.18 <= pt[1] <= 0.43
        )

    def _sample_workspace_point(self) -> np.ndarray:
        for _ in range(100):
            x = self.np_random.uniform(-0.14, 0.14)
            z = self.np_random.uniform(0.19, 0.42)
            pt = np.array([x, z], dtype=np.float64)
            if self._is_valid_workspace_point(pt):
                return pt
        return np.array([0.0, 0.27], dtype=np.float64)

    def _get_ee_pos(self) -> np.ndarray:
        pos = self.data.site_xpos[self.tip_l]
        return np.array([pos[0], pos[2]], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        q_l = self.data.qpos[self.q_lb]
        q_r = self.data.qpos[self.q_rb]
        qd_l = self.data.qvel[self.v_lb]
        qd_r = self.data.qvel[self.v_rb]
        ee = self._get_ee_pos()
        err = self.target_pos - ee

        return np.array(
            [
                q_l,
                q_r,
                qd_l,
                qd_r,
                ee[0],
                ee[1],
                self.target_pos[0],
                self.target_pos[1],
                err[0],
                err[1],
            ],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Sample a valid target point (or use user-provided target in options)
        if options is not None and "target" in options:
            self.target_pos = np.asarray(options["target"], dtype=np.float64)
        else:
            self.target_pos = self._sample_workspace_point()

        # Randomize starting pose 60% of the time so policy generalizes across the workspace
        if (
            self.randomize_start
            and HAS_ANALYTICAL_IK
            and (options is None or "start_pos" in options or self.np_random.random() < 0.6)
        ):
            start_pt = (
                np.asarray(options["start_pos"], dtype=np.float64)
                if (options is not None and "start_pos" in options)
                else self._sample_workspace_point()
            )
            try:
                q_act = IK(float(start_pt[0]), float(start_pt[1]))
                _, q_pass = FK(q_act, return_passive=True)
                self.data.qpos[self.q_lb] = q_act[0]
                self.data.qpos[self.q_le] = q_pass[0]
                self.data.qpos[self.q_rb] = q_act[1]
                self.data.qpos[self.q_re] = q_pass[1]
            except ValueError:
                mujoco.mj_resetData(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self._trail.clear()
        self._trail.append(self.data.site_xpos[self.tip_l].copy())

        obs = self._get_obs()
        info = {"dist_mm": float(np.linalg.norm(self._get_ee_pos() - self.target_pos) * 1e3)}
        return obs, info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        tau = action * self.max_torque

        self.data.ctrl[self.act_l] = float(tau[0])
        self.data.ctrl[self.act_r] = float(tau[1])

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self._trail.append(self.data.site_xpos[self.tip_l].copy())

        ee = self._get_ee_pos()
        dist = float(np.linalg.norm(ee - self.target_pos))
        qd_norm = float(np.hypot(self.data.qvel[self.v_lb], self.data.qvel[self.v_rb]))

        # Closed-loop constraint integrity check
        loop_err = float(
            np.linalg.norm(
                self.data.site_xpos[self.tip_l] - self.data.site_xpos[self.tip_r]
            )
        )

        # Reward shaping:
        # 1. Global distance gradient (-4.0 * dist)
        # 2. Sharp local precision basin (+1.5 * exp(-25 * dist))
        # 3. Settling bonus when within 5 mm and nearly stationary
        # 4. Control effort & action-rate smoothness penalties
        reward = (
            -4.0 * dist
            + 1.5 * float(np.exp(-25.0 * dist))
            - 0.002 * float(np.sum(tau ** 2))
            - 0.005 * float(np.sum((action - self.prev_action) ** 2))
        )

        is_success = dist < self.success_thresh and qd_norm < 0.5
        if is_success:
            reward += 2.0

        self.prev_action = action.copy()
        obs = self._get_obs()

        terminated = False
        if np.any(np.isnan(obs)) or loop_err > 0.015:
            reward = -10.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        info = {
            "dist_mm": dist * 1e3,
            "is_success": is_success,
            "peak_torque": float(np.max(np.abs(tau))),
        }
        return obs, float(reward), terminated, truncated, info

    def _add_sphere(self, scene, pos, radius, rgba):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([radius, 0.0, 0.0], dtype=np.float64),
            pos=np.asarray(pos, dtype=np.float64),
            mat=np.eye(3).flatten(),
            rgba=np.array(rgba, dtype=np.float32),
        )
        scene.ngeom += 1

    def _add_segment(self, scene, p1, p2, radius, rgba):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p1, p2)
        scene.ngeom += 1

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0.0, 0.0, 0.34]
            self._cam.distance = 0.90
            self._cam.azimuth = 90.0
            self._cam.elevation = 0.0

        self._renderer.update_scene(self.data, camera=self._cam)

        # Draw target marker (green sphere)
        target_3d = [self.target_pos[0], 0.0, self.target_pos[1]]
        self._add_sphere(self._renderer.scene, target_3d, 0.008, [0.1, 0.85, 0.25, 0.9])

        # Draw fading trajectory trail (red capsules)
        pts = list(self._trail)
        for i in range(len(pts) - 1):
            alpha = (i + 1) / len(pts)
            self._add_segment(
                self._renderer.scene, pts[i], pts[i + 1], 0.0025, [0.95, 0.15, 0.15, alpha]
            )

        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = FiveBarReachEnv()
    check_env(env, warn=True)
    obs, info = env.reset(seed=42)
    print("Environment check passed!")
    print(f"Obs shape: {obs.shape} | Action shape: {env.action_space.shape}")
    print(f"Initial target: ({obs[6]:+.3f}, {obs[7]:.3f}) m | Initial dist: {info['dist_mm']:.2f} mm")
    env.close()
