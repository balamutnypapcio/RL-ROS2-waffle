"""Gymnasium environment: TurtleBot3 Waffle Pi drives to a goal on a generated grid map.

Reuses the existing parts:
    make_scene.py        -> scene XML with a pool of blocks (generate it first)
    layout_generator.py  -> random map, start and goal
    show_layout.py       -> LayoutPlacer puts the layout into the simulation
    lidar.py             -> LiDAR scan (part of the observation)
    controller.py        -> differential drive: [v, omega] -> wheel velocities

Quick check (also done in tests/test_nav_env.py):
    python -c "from tb3_nav.nav_env import NavEnv; from stable_baselines3.common.env_checker import check_env; check_env(NavEnv())"
"""

import warnings
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from tb3_nav.controller import RobotController
from tb3_nav.layout_generator import generate_layout, bfs_distances
from tb3_nav.lidar import MAX_RANGE, Lidar
from tb3_nav.make_scene import MODEL_DIR
from tb3_nav.show_layout import LayoutPlacer
from tb3_nav.geometry import goal_distance_angle

PHYSICS_TIMESTEP = 0.005  # seconds per physics step
FRAME_SKIP = 10  # physics steps per env step (timestep 10 x 0.005s = 0.05s per action)
MAX_EPISODE_STEPS = 500  # env steps before truncation
GOAL_OFFSET = 0.2
SAFE_DIST = 0.25  # [m] LiDAR distance below which the proximity penalty starts
MIN_DIST = 0.15  # [m] LiDAR distance at which the penalty is full
PROXIMITY_PENALTY = (
    -0.1
)  # reward per step at MIN_DIST or closer, scales linearly to 0 at SAFE_DIST
PROGRESS_SCALE = 10
TIME_PENALTY = -0.01
GOAL_REWARD = 30
COLLISION_PENALTY = -50
STALL_PENALTY = -0.02  # reward per step after STALL_GRACE steps without a new path record
STALL_END_PENALTY = -25  # reward when the episode ends after STALL_LIMIT steps without a record
EXPLORE_BONUS = 0  # reward for entering a grid cell for the first time in the episode
# Default reward weights; a run can change any of them: NavEnv(reward={"goal": 100}) / tb3-train --reward goal=100
REWARD = dict(
    progress=PROGRESS_SCALE,
    time=TIME_PENALTY,
    goal=GOAL_REWARD,
    collision=COLLISION_PENALTY,
    proximity=PROXIMITY_PENALTY,
    stall=STALL_PENALTY,
    stall_end=STALL_END_PENALTY,
    explore=EXPLORE_BONUS,
)

# Stagnation: counted from the last new record of the path distance (not from the last step forward)
RECORD_EPS = 0.02  # [m] a new record must beat the best path distance by more than this
STALL_GRACE = 60  # steps (3 s) without a record before the stall penalty starts
STALL_LIMIT = 400  # steps (20 s) without a record that end the episode (outcome "stall")
# explore=True (unknown map): stagnation is counted from the last NEW CELL instead. One cell takes ~54 steps
# at full speed, so 800 steps let the robot drive back ~14 cells out of a dead end before the episode ends.
EXPLORE_STALL_LIMIT = 800

# Path distance field (reward only): PATH_SUB x PATH_SUB nodes per cell (0.1 m at cell 0.7 m), odd so the
# cell center is a node. Moves: 8 neighbours + knight moves, (d_row, d_col, length in nodes).
PATH_SUB = 7
PATH_MOVES = [
    (di, dj, float(np.hypot(di, dj)))
    for di in (-2, -1, 0, 1, 2)
    for dj in (-2, -1, 0, 1, 2)
    if (abs(di), abs(dj)) in {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)}
]

DIST_NORM = 7.07  # [m] distance normalisation, fixed so models transfer between scenes (= old 10x0.5 diagonal)
N_GOAL_INPUTS = 5  # inputs after the LiDAR rays: v, omega, distance, sin, cos (then stall, then the visit map)
VISIT_NORM = 3  # visits of a cell at which its visit-map input reaches 1 (1 visit -> 0.33)


def visit_map_size(n_inputs: int, n_rays: int = 36) -> int:
    """Side of the visit-map window of a model with n_inputs observation inputs (0 = no visit map).

    Used by the benchmark / player / training to build the env that fits a saved model.
    Models without a visit map (41 or 42 inputs) give 0.
    """
    extra = n_inputs - (n_rays + N_GOAL_INPUTS + 1)
    if extra <= 0:
        return 0
    side = int(round(extra**0.5))
    if side * side != extra or side < 3 or side % 2 == 0:
        raise ValueError(
            f"{n_inputs} inputs don't fit {n_rays} rays + {N_GOAL_INPUTS + 1} + an odd square visit map"
        )
    return side


def worst_stall_cost(weights: dict, limit: int = STALL_LIMIT) -> float:
    """Total reward of the worst way to get stuck: no record for `limit` steps, then the stall end.

    Must stay smaller in magnitude than the collision penalty, otherwise driving into a wall
    is the cheaper way out of a dead end. With the default weights: 400 x -0.01 + 340 x -0.02 - 25 = -35.8.
    """
    return (
        limit * weights["time"]
        + (limit - STALL_GRACE) * weights["stall"]
        + weights["stall_end"]
    )


class NavEnv(gym.Env):
    """Robot has to reach the goal without hitting walls.

    Action:      [v, omega] in [-1, 1], scaled to the robot's max speed / max turn rate.
    Observation: n_rays + 6 (+ visit_map^2) values in [-1, 1] (42 with the default 36 rays, 67 with visit_map=5):
                 [LiDAR ranges / max range (n_rays), v, omega (from the wheels, normalised),
                  distance to the goal / DIST_NORM (clipped to 1), sin, cos of the goal angle in the robot frame,
                  stall = steps since the last path record / STALL_LIMIT (clipped to 1),
                  visit map (only with visit_map > 0): visits / VISIT_NORM (clipped to 1) of the
                  visit_map x visit_map cells around the robot, turned with the robot (row 0 = farthest
                  ahead, column 0 = farthest left), 0 outside the arena]
                 New inputs are appended at the end, so models without them can use obs[:n_inputs].
    explore=True (the map is unknown to the robot): the stall counter, and so the stall input, penalty and
                 episode end, counts steps since the robot last entered a cell it had not visited in this
                 episode (limit EXPLORE_STALL_LIMIT). The robot can measure that itself. With explore=False
                 the counter uses the path distance around the walls, which a real robot without a map
                 does not know. The path distance is then used only in the progress reward (training).
    Episode end: goal, collision, stall (STALL_LIMIT steps without a path record, only with
                 stall_terminate=True) or the step limit (truncation, outcome "timeout").
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scene: Path = MODEL_DIR / "scene_grid.xml",
        mode: str | tuple[str, ...] = "random",
        n_obstacles: int | tuple[int, int] = 3,
        min_dist_cells: int = 2,
        max_steps: int = MAX_EPISODE_STEPS,
        n_rays: int = 36,
        fov_deg: float = 360.0,
        reward: dict | None = None,
        stall_terminate: bool = True,
        visit_map: int = 0,
        explore: bool = False,
    ):
        super().__init__()
        if visit_map < 0 or (visit_map > 0 and (visit_map % 2 == 0 or visit_map < 3)):
            raise ValueError("visit_map must be 0 (off) or an odd window side (3, 5, 7, ...)")
        self.visit_map = visit_map
        unknown = set(reward or {}) - set(REWARD)
        if unknown:  # a typo like "gol" must stop the run, not silently use the default
            raise ValueError(
                f"unknown reward weights {unknown}, allowed: {list(REWARD)}"
            )
        self.reward = {**REWARD, **(reward or {})}
        self.explore = explore
        self.stall_limit = EXPLORE_STALL_LIMIT if explore else STALL_LIMIT
        stall_cost = worst_stall_cost(self.reward, self.stall_limit)
        if stall_terminate and abs(stall_cost) >= abs(self.reward["collision"]):
            warnings.warn(
                f"getting stuck costs up to {stall_cost:.1f}, "
                f"not less than a collision ({self.reward['collision']}): crashing is the cheaper way out",
                stacklevel=2,
            )
        self.stall_terminate = stall_terminate

        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)

        self.model.opt.timestep = PHYSICS_TIMESTEP
        self.placer = LayoutPlacer(self.model)
        self.lidar = Lidar(self.model, fov_deg=fov_deg, n_rays=n_rays)
        self.controller = RobotController(self.model, mode="rl")

        # Layout generator settings (difficulty), can be changed later by the curriculum
        self.set_difficulty(mode, n_obstacles, min_dist_cells, max_steps)
        self.max_goal_dist = DIST_NORM

        self.robot_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "base"
        )
        self.robot_wheel_ids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ("wheel_left", "wheel_right")
        )

        # Geoms for collision checks -- change from distance to mujoco collisions
        # robot = every geom of the robot's body tree -- base and wheels
        # obstacle = outer walls and stuff
        self.robot_geoms = set()
        self.obstacle_geoms = set()
        for g in range(self.model.ngeom):
            body = self.model.geom_bodyid[g]
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if self.model.body_rootid[body] == self.robot_body_id:
                self.robot_geoms.add(g)
            elif name.startswith(("wall_", "block_")):
                self.obstacle_geoms.add(g)

        # Normalized action, scaled in _apply_action
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation size and bounds to match what _get_obs returns
        # LiDAR + v, omega, distance, sin, cos + stall + visit map window
        obs_size = n_rays + N_GOAL_INPUTS + 1 + visit_map * visit_map
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        # Episode state, filled in reset()
        self.layout = None
        self.goal_xy = np.zeros(2)
        self.steps = 0
        self.last_scan = np.zeros(n_rays)
        self.outcome = None
        self.min_obstacle_dist = (
            MAX_RANGE  # distance to the closest obstacle, updated in step()
        )
        self.collided = False
        self.prev_path_dist = 0.0  # path distance after the previous step (progress = its change)
        self.best_path_dist = 0.0  # best path distance of the episode (stall counter)
        self.steps_since_record = 0
        self.path_progress = 0.0  # change of the path distance in the last step [m], > 0 = closer
        # memory: how many times the robot entered each grid cell [row, col] in this episode
        self.visits = np.zeros((self.placer.grid_size, self.placer.grid_size), dtype=np.int32)
        self.robot_cell = None
        self.entered_new_cell = False  # in the last step: first visit of a cell in this episode
        # window offsets in the robot frame [m]: row 0 = farthest ahead, column 0 = farthest left
        half = visit_map // 2
        ahead, left = np.meshgrid(
            np.arange(half, -half - 1, -1), np.arange(half, -half - 1, -1), indexing="ij"
        )
        self.visit_offsets = np.stack([ahead.ravel(), left.ravel()], axis=1) * self.placer.cell_size

    # -------------------------- Gymnasium API -------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # seeds self.np_random

        # Difficulty of this episode: random map type and obstacle count from the allowed ranges
        mode = str(self.np_random.choice(self.modes))
        n_obstacles = int(
            self.np_random.integers(
                self.n_obstacles_range[0], self.n_obstacles_range[1] + 1
            )
        )
        self.layout = generate_layout(
            self.placer.grid_size,
            self.np_random,
            mode=mode,
            n_obstacles=n_obstacles,
            min_dist_cells=self.min_dist_cells,
        )
        self.placer.apply(self.data, self.layout)
        mujoco.mj_forward(self.model, self.data)

        self.goal_xy = self.data.mocap_pos[self.placer.goal_mocap][:2].copy()
        self.steps = 0
        self.outcome = None
        self.min_obstacle_dist = MAX_RANGE
        # map info used ONLY in the reward, the policy never sees it
        self.goal_bfs = bfs_distances(self.layout.grid, self.layout.goal)
        self.path_field = self._path_field()
        self.prev_path_dist = self._path_dist()
        self.best_path_dist = self.prev_path_dist
        self.steps_since_record = 0
        self.path_progress = 0.0
        self.visits[:] = 0
        self.robot_cell = None
        self._update_visits()  # the start cell counts as the first visit

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray):
        self._apply_action(action)
        self.collided = False
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
            if self._touching_obstacle():
                self.collided = True
        self.steps += 1
        self._update_visits()

        self._update_path_state()  # before _get_obs: the stall input uses the new counter
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_terminated()
        truncated = self.steps >= self.max_steps
        self.min_obstacle_dist = min(self.min_obstacle_dist, self.last_scan.min())
        if terminated:
            if self._goal_reached():
                self.outcome = "goal"
            elif self._collided():
                self.outcome = "collision"
            else:
                self.outcome = "stall"
        elif truncated:
            self.outcome = "timeout"
        else:
            self.outcome = None

        return obs, reward, terminated, truncated, self._get_info()

    def set_difficulty(
        self,
        mode: str | tuple[str, ...],
        n_obstacles: int | tuple[int, int],
        min_dist_cells: int,
        max_steps: int = MAX_EPISODE_STEPS,
    ) -> None:
        """Set the task difficulty, used from the next reset().

        mode:        one map type or a tuple of them (one is drawn per episode)
        n_obstacles: fixed count or (min, max) range, drawn per episode (only for mode "random")
        Called by the curriculum through VecEnv.env_method("set_difficulty", ...).
        """
        self.modes = (mode,) if isinstance(mode, str) else tuple(mode)
        self.n_obstacles_range = (
            (n_obstacles, n_obstacles)
            if isinstance(n_obstacles, int)
            else tuple(n_obstacles)
        )
        self.min_dist_cells = min_dist_cells
        self.max_steps = max_steps

    # ------------------------------------------------------------------ helpers to fill in

    def _apply_action(self, action: np.ndarray) -> None:
        """Scale the normalized action to [v, omega] and send it to the wheels."""
        action = np.clip(action, -1, 1)
        v = action[0] * self.controller.max_speed
        omega = action[1] * self.controller.max_turn
        self.controller.apply_control(self.data, [v, omega])

    def _get_obs(self) -> np.ndarray:
        """Observation for the policy, must match self.observation_space (shape, dtype float32, bounds)."""
        # lidar scan (self.lidar.scan(self.data)), normalize by max_range
        self.last_scan = self.lidar.scan(self.data)
        lidar_scan = self.last_scan / self.lidar.get_max_range()

        # goal relative to the robot (distance, sin/cos of the angle in the robot frame)
        robot_xy, robot_yaw = self._robot_pose()
        distance, angle = goal_distance_angle(robot_xy, robot_yaw, self.goal_xy)
        sin = np.sin(angle)
        cos = np.cos(angle)
        normalized_distance = min(distance / self.max_goal_dist, 1.0)

        w_left_omega = self.data.joint(self.robot_wheel_ids[0]).qvel[0]
        w_right_omega = self.data.joint(self.robot_wheel_ids[1]).qvel[0]
        v = self.controller.wheel_radius * (w_left_omega + w_right_omega) / 2
        omega = (
            self.controller.wheel_radius
            * (w_right_omega - w_left_omega)
            / self.controller.wheel_separation
        )
        v = v / self.controller.max_speed
        omega = omega / self.controller.max_turn

        # the episode ends when this reaches 1 (stall_terminate), so the policy must see it
        stall = min(self.steps_since_record / self.stall_limit, 1.0)
        return np.concatenate(
            [
                lidar_scan,
                [v, omega],
                [normalized_distance, sin, cos],
                [stall],  # after the 41 older inputs: 41-input models use obs[:41]
                self._visit_window(),  # empty without a visit map
            ]
        ).astype(np.float32)

    def _cell_of(self, xy: np.ndarray) -> tuple[int, int] | None:
        """Grid cell (row, col) of a world point, None outside the arena (same indexing as layout.grid)."""
        cs, n = self.placer.cell_size, self.placer.grid_size
        half = n * cs / 2
        col, row = int((xy[0] + half) // cs), int((xy[1] + half) // cs)
        if 0 <= row < n and 0 <= col < n:
            return row, col
        return None

    def _update_visits(self) -> None:
        """Count a visit when the robot enters a new cell (staying in a cell is not a new visit)."""
        cell = self._cell_of(self._robot_pose()[0])
        self.entered_new_cell = False
        if cell is not None and cell != self.robot_cell:
            self.entered_new_cell = bool(self.visits[cell] == 0)
            self.visits[cell] += 1
            self.robot_cell = cell

    def _visit_window(self) -> np.ndarray:
        """visit_map x visit_map visit counts around the robot, turned with the robot, in [0, 1] (flattened)."""
        if self.visit_map == 0:
            return np.zeros(0)
        xy, yaw = self._robot_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        ahead, left = self.visit_offsets[:, 0], self.visit_offsets[:, 1]
        x = xy[0] + c * ahead - s * left  # robot frame -> world
        y = xy[1] + s * ahead + c * left
        cs, n = self.placer.cell_size, self.placer.grid_size
        half = n * cs / 2
        col = np.floor((x + half) / cs).astype(int)
        row = np.floor((y + half) / cs).astype(int)
        inside = (row >= 0) & (row < n) & (col >= 0) & (col < n)
        window = np.zeros(len(x))
        window[inside] = np.minimum(self.visits[row[inside], col[inside]] / VISIT_NORM, 1.0)
        return window

    def _update_path_state(self) -> None:
        """Path progress of the last step and the stall counter (steps since the last path record,
        or since the last new cell with explore=True)."""
        path_dist = self._path_dist()
        self.path_progress = self.prev_path_dist - path_dist  # < 0 when the robot drives away
        self.prev_path_dist = path_dist
        record = path_dist < self.best_path_dist - RECORD_EPS
        if record:
            self.best_path_dist = path_dist
        if self.entered_new_cell if self.explore else record:
            self.steps_since_record = 0
        else:
            self.steps_since_record += 1

    def _compute_reward(self) -> float:
        """Reward for the last step (call after _update_path_state and _get_obs)."""
        w = self.reward
        reward = w["progress"] * self.path_progress + w["time"] + self._proximity_penalty()
        if self.steps_since_record > STALL_GRACE:
            reward += w["stall"]
        if self.entered_new_cell:
            reward += w["explore"]
        if self._goal_reached():
            reward += w["goal"]
        elif self._collided():
            reward += w["collision"]
        elif self._stalled():
            reward += w["stall_end"]
        return reward

    def _proximity_penalty(self) -> float:
        """Negative reward for being close to an obstacle, 0 when farther than SAFE_DIST."""
        closest = float(self.last_scan.min())
        closeness = (SAFE_DIST - closest) / (
            SAFE_DIST - MIN_DIST
        )  # 0 at SAFE_DIST, 1 at MIN_DIST
        closeness = float(np.clip(closeness, 0.0, 1.0))
        return self.reward["proximity"] * closeness

    def _is_terminated(self) -> bool:
        """True when the episode ends by itself: goal reached, collision or stall."""
        return bool(self._goal_reached() or self._collided() or self._stalled())

    def _stalled(self) -> bool:
        """True when the robot has not set a path record for STALL_LIMIT steps (and stalls end episodes)."""
        return self.stall_terminate and self.steps_since_record >= self.stall_limit

    def _get_info(self) -> dict:
        """Extra data for debugging / evaluation (not seen by the policy)."""
        # "is_success" is read by SB3 (EvalCallback -> eval/success_rate) and by the curriculum
        return {
            "steps": self.steps,
            "is_success": self._goal_reached(),
            "outcome": self.outcome,
            "min_obstacle_dist": self.min_obstacle_dist,
        }

    def _goal_reached(self) -> bool:
        return self._goal_dist() <= GOAL_OFFSET

    def _collided(self) -> bool:
        """True if the robot touched a wall or block during the last step (set in step())."""
        return self.collided

    def _touching_obstacle(self) -> bool:
        """True if MuJoCo reports a contact between the robot and a wall / block right now."""
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            if (g1 in self.robot_geoms and g2 in self.obstacle_geoms) or (
                g2 in self.robot_geoms and g1 in self.obstacle_geoms
            ):
                return True
        return False

    def _path_dist(self) -> float:
        """Continuous distance to the goal around the walls [m]. Reward only.

        Bilinear interpolation of the distance field made in reset() (_path_field), so it changes
        smoothly with the robot position. In the goal's free space it is close to the straight-line
        distance to the goal (within ~3%).
        """
        x, y = self._robot_pose()[0]
        field = self.path_field
        h = self.placer.cell_size / PATH_SUB
        half = self.placer.grid_size * self.placer.cell_size / 2
        last = field.shape[0] - 1
        u = float(np.clip((x + half) / h - 0.5, 0, last))  # node index along x (columns)
        v = float(np.clip((y + half) / h - 0.5, 0, last))  # ... along y (rows), as cell_center
        j, i = min(int(u), last - 1), min(int(v), last - 1)
        fu, fv = u - j, v - i
        top = field[i, j] * (1 - fu) + field[i, j + 1] * fu
        bottom = field[i + 1, j] * (1 - fu) + field[i + 1, j + 1] * fu
        return float(top * (1 - fv) + bottom * fv)

    def _path_field(self) -> np.ndarray:
        """Shortest distance to the goal around the walls at PATH_SUB x PATH_SUB nodes per cell [m].

        Row ~ y, column ~ x, node (i, j) at the center of its sub-cell; the goal is the node at the
        goal cell's center. Moves to the 8 neighbours and knight moves (16 directions, error vs. the
        straight line <= ~3%). Starts from an upper bound from the cell BFS and relaxes until nothing
        changes. Wall nodes take a value from their free neighbours but don't pass it on, so the
        interpolation next to a wall stays continuous and never leaks to the other side.
        """
        s, h = PATH_SUB, self.placer.cell_size / PATH_SUB
        free = np.repeat(np.repeat(self.goal_bfs >= 0, s, axis=0), s, axis=1)
        # upper bound: BFS cells x cell_size + 8-direction path from the node to its cell center
        k = np.abs(np.arange(free.shape[0]) % s - s // 2)
        dy, dx = np.meshgrid(k, k, indexing="ij")
        octile = (np.maximum(dx, dy) + (np.sqrt(2) - 1) * np.minimum(dx, dy)) * h
        bfs = np.repeat(np.repeat(self.goal_bfs, s, axis=0), s, axis=1)
        field = np.where(free, bfs * self.placer.cell_size + octile, np.inf)

        def relax(src: np.ndarray) -> np.ndarray:
            padded = np.pad(src, 2, constant_values=np.inf)
            n = src.shape[0]
            best = np.full_like(src, np.inf)
            for di, dj, w in PATH_MOVES:
                best = np.minimum(best, padded[2 + di : 2 + di + n, 2 + dj : 2 + dj + n] + w * h)
            return best

        while True:
            new = np.where(free, np.minimum(field, relax(field)), np.inf)
            if np.array_equal(new, field):
                break
            field = new
        field = np.where(free, field, relax(field))  # wall nodes next to free space
        return np.where(np.isfinite(field), field, field[np.isfinite(field)].max())

    def _goal_dist(self) -> float:
        robot_xy, robot_yaw = self._robot_pose()
        return goal_distance_angle(robot_xy, robot_yaw, self.goal_xy)[0]

    # ----------------------- small utilities -------------------------------------------

    def _robot_pose(self) -> tuple[np.ndarray, float]:
        """Robot (x, y) of the body origin and yaw [rad] in the world frame."""
        xy = self.data.xpos[self.robot_body_id][:2].copy()
        mat = self.data.xmat[self.robot_body_id].reshape(3, 3)
        yaw = float(np.arctan2(mat[1, 0], mat[0, 0]))
        return xy, yaw
