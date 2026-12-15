import mujoco
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from tb3_nav.layout_generator import WALL
from tb3_nav.make_scene import cell_center
from tb3_nav.nav_env import (
    EXPLORE_STALL_LIMIT,
    REWARD,
    STALL_GRACE,
    STALL_LIMIT,
    TIME_PENALTY,
    VISIT_NORM,
    NavEnv,
    visit_map_size,
    worst_stall_cost,
)
from tb3_nav.train_ppo import STAGES


def _teleport(env, xy, quat=None):
    """Put the robot at xy (and orientation quat); the jump itself is not progress."""
    q = env.placer.robot_qpos
    env.data.qpos[q : q + 2] = xy
    if quat is not None:
        env.data.qpos[q + 3 : q + 7] = quat
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    env.prev_path_dist = env.best_path_dist = env._path_dist()


@pytest.mark.parametrize("stage", range(len(STAGES)))
def test_check_env_every_stage(stage):
    check_env(NavEnv(**STAGES[stage]))


def test_reset_observation_in_bounds():
    env = NavEnv()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["is_success"] is False


def test_observation_has_42_inputs_in_bounds():
    env = NavEnv(**STAGES[-1])
    assert env.observation_space.shape == (42,)  # 36 LiDAR + v, omega + distance, sin, cos + stall
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        obs, _, terminated, truncated, _ = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        assert obs.shape == (42,) and obs.dtype == np.float32
        assert np.all(obs >= -1) and np.all(obs <= 1)
        if terminated or truncated:
            obs, _ = env.reset()


def test_stall_input_is_last_and_counts_steps_without_record():
    env = NavEnv()
    obs, _ = env.reset(seed=1)
    assert obs[-1] == 0
    for _ in range(40):  # standing still: no new record
        obs, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert obs[-1] == pytest.approx(40 / STALL_LIMIT)


def test_set_difficulty_used_from_next_reset():
    env = NavEnv(**STAGES[0])
    env.set_difficulty(**STAGES[-1])
    assert env.modes == tuple(STAGES[-1]["mode"])
    assert env.max_steps == STAGES[-1]["max_steps"]
    env.reset(seed=0)  # must not fail with the new settings


def test_reaching_goal_gives_bonus_and_ends_episode():
    env = NavEnv()
    env.reset(seed=1)  # seed 1: goal away from walls
    _teleport(env, env.goal_xy)

    _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
    assert terminated and not truncated
    assert info["is_success"]
    assert info["outcome"] == "goal"
    assert reward > 10


def test_touching_a_block_is_a_collision():
    env = NavEnv(n_obstacles=10)
    env.reset(seed=0)
    row, col = np.argwhere(env.layout.grid == WALL)[0]  # first wall cell of the map
    x, y = cell_center(int(row), int(col), env.placer.grid_size, env.placer.cell_size)
    # robot front ~3 cm inside the block's left side, facing +x (towards the block)
    _teleport(env, [x - (env.placer.cell_size / 2 + 0.05), y], [1, 0, 0, 0])

    _, reward, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert terminated
    assert info["outcome"] == "collision"
    assert reward < -40


def test_start_position_is_not_a_collision():
    env = NavEnv(n_obstacles=10)
    for seed in range(20):
        env.reset(seed=seed)
        _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert not terminated, f"seed {seed}: {info['outcome']}"


def test_close_to_a_block_is_penalized_but_not_a_collision():
    env = NavEnv(n_obstacles=10)
    env.reset(seed=0)
    row, col = np.argwhere(env.layout.grid == WALL)[0]
    x, y = cell_center(int(row), int(col), env.placer.grid_size, env.placer.cell_size)
    # ~7 cm gap between the robot front and the block
    _teleport(env, [x - (env.placer.cell_size / 2 + 0.15), y], [1, 0, 0, 0])

    _, reward, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert not terminated
    assert info["outcome"] is None
    assert env._proximity_penalty() < 0
    assert reward < TIME_PENALTY  # worse than just standing far from walls


# ------------------------------- path distance and progress -----------------------------


def test_path_dist_is_straight_line_near_the_goal():
    env = NavEnv()
    env.reset(seed=1)
    for d in (0.1, 0.3):
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            _teleport(env, env.goal_xy + d * np.array([np.cos(angle), np.sin(angle)]))
            assert env._path_dist() == pytest.approx(d, abs=0.015)


def test_path_dist_goes_around_walls():
    env = NavEnv(mode="maze", min_dist_cells=5)
    for seed in range(6):
        env.reset(seed=seed)
        straight = np.linalg.norm(env._robot_pose()[0] - env.goal_xy)
        cells = env.goal_bfs[env.layout.start] * env.placer.cell_size  # steps between cell centers
        # between the straight line and the path from cell center to cell center (no corner cutting)
        assert straight - 1e-6 <= env._path_dist() <= cells + 1e-6
    env.reset(seed=5)  # seed 5: goal 1.5 m away, but behind maze walls
    assert env._path_dist() > 3 * np.linalg.norm(env._robot_pose()[0] - env.goal_xy)


@pytest.mark.parametrize("stage", [2, 3, 4])
def test_path_dist_is_continuous(stage):
    """Random rollouts: the path distance never jumps, it changes at most by the distance driven."""
    env = NavEnv(**STAGES[stage], stall_terminate=False)
    rng = np.random.default_rng(stage)
    biggest = 0.0
    for episode in range(15):
        env.reset(seed=100 * stage + episode)
        prev = env._path_dist()
        action = rng.uniform(-1, 1, 2)
        for k in range(400):
            if k % 15 == 0:
                action = rng.uniform(-1, 1, 2)
                action[0] = abs(action[0])  # mostly forward, so the robot crosses many cells
            _, _, terminated, truncated, _ = env.step(action.astype(np.float32))
            biggest = max(biggest, abs(env._path_dist() - prev))
            prev = env._path_dist()
            if terminated or truncated:
                break
    assert biggest < 0.05


def test_progress_is_the_change_of_path_dist_and_can_be_negative():
    env = NavEnv(reward={"time": 0.0, "proximity": 0.0, "stall": 0.0})
    env.reset(seed=1)
    total, dists = 0.0, [env._path_dist()]
    for action in ([1.0, 0.0],) * 30 + ([-1.0, 0.0],) * 30:  # forward, then back
        _, reward, terminated, truncated, _ = env.step(np.array(action, dtype=np.float32))
        total += reward
        dists.append(env._path_dist())
        assert not (terminated or truncated)
    steps = np.diff(dists)
    assert (steps > 0).any() and (steps < 0).any()  # driving away is negative progress
    # the sum telescopes: total progress = start distance - end distance
    assert total == pytest.approx(REWARD["progress"] * (dists[0] - dists[-1]))


# ------------------------------- stall -------------------------------------------------


def test_spinning_in_place_ends_with_stall():
    env = NavEnv(**STAGES[2])
    env.reset(seed=3)
    for _ in range(env.max_steps):
        _, reward, terminated, truncated, info = env.step(np.array([0.3, 1.0], dtype=np.float32))
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info["outcome"] == "stall"
    assert STALL_LIMIT <= info["steps"] < env.max_steps
    assert reward < REWARD["stall_end"] / 2  # the stall end penalty was given


def test_spinning_without_stall_terminate_is_a_timeout():
    env = NavEnv(**STAGES[2], stall_terminate=False)
    env.reset(seed=3)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(np.array([0.3, 1.0], dtype=np.float32))
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert info["outcome"] == "timeout"
    assert info["steps"] == env.max_steps


def test_stall_penalty_starts_after_grace():
    env = NavEnv(reward={"proximity": 0.0})
    env.reset(seed=1)
    rewards = [env.step(np.zeros(2, dtype=np.float32))[1] for _ in range(STALL_GRACE + 5)]
    # standing still: no progress, only time ... then time + stall
    assert rewards[STALL_GRACE - 1] == pytest.approx(TIME_PENALTY, abs=1e-6)
    assert rewards[STALL_GRACE + 1] == pytest.approx(TIME_PENALTY + REWARD["stall"], abs=1e-6)


def test_getting_stuck_is_cheaper_than_a_collision():
    """The worst stall (penalties until the stall end) must cost less than a crash,
    otherwise the robot learns to drive into a wall when it doesn't know where to go."""
    assert worst_stall_cost(REWARD) == pytest.approx(
        STALL_LIMIT * REWARD["time"] + (STALL_LIMIT - STALL_GRACE) * REWARD["stall"] + REWARD["stall_end"]
    )
    assert abs(worst_stall_cost(REWARD)) < abs(REWARD["collision"])


def test_stall_more_expensive_than_collision_warns():
    with pytest.warns(UserWarning):
        NavEnv(reward={"collision": -15})


# ------------------------------- reward weights ----------------------------------------


def test_reward_weights_can_be_changed():
    rewards = []
    for weights in (None, {"time": -1.0}):
        env = NavEnv(reward=weights)
        env.reset(seed=1)
        rewards.append(env.step(np.zeros(2, dtype=np.float32))[1])
    # same map and physics, only the time weight differs
    assert rewards[1] - rewards[0] == pytest.approx(-1.0 - TIME_PENALTY)


def test_unknown_reward_weight_is_an_error():
    with pytest.raises(ValueError):
        NavEnv(reward={"gol": 100})


# ------------------------------- visit map (memory) -------------------------------------


def _put_robot(env, row, col, yaw):
    """Teleport the robot to the center of cell (row, col), heading yaw [rad]."""
    x, y = cell_center(row, col, env.placer.grid_size, env.placer.cell_size)
    _teleport(env, [x, y], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def test_visit_map_off_by_default_keeps_the_observation():
    assert NavEnv().observation_space.shape == (42,)
    assert NavEnv(visit_map=5).observation_space.shape == (42 + 25,)


@pytest.mark.parametrize("side", [-1, 1, 4])
def test_visit_map_must_be_odd(side):
    with pytest.raises(ValueError):
        NavEnv(visit_map=side)


def test_check_env_with_visit_map():
    check_env(NavEnv(**STAGES[-1], visit_map=5))


def test_visit_map_size_from_number_of_inputs():
    assert visit_map_size(42) == 0
    assert visit_map_size(41) == 0  # models before the stall input
    assert visit_map_size(67) == 5
    assert visit_map_size(51) == 3
    for bad in (43, 50):  # 1x1 window / not a square
        with pytest.raises(ValueError):
            visit_map_size(bad)


def test_visit_map_keeps_the_first_42_inputs():
    plain, memory = NavEnv(), NavEnv(visit_map=5)
    obs_plain, _ = plain.reset(seed=0)
    obs_memory, _ = memory.reset(seed=0)
    np.testing.assert_array_equal(obs_plain, obs_memory[:42])


def test_start_cell_is_visited_once():
    env = NavEnv(visit_map=5)
    obs, _ = env.reset(seed=0)
    window = obs[-25:].reshape(5, 5)
    assert window[2, 2] == pytest.approx(1 / VISIT_NORM)  # robot in the middle
    assert window.sum() == pytest.approx(1 / VISIT_NORM)  # nothing else visited yet
    assert env.visits.sum() == 1


def test_entering_a_cell_counts_once_and_coming_back_counts_again():
    env = NavEnv(visit_map=5)
    env.reset(seed=0)
    env.visits[:] = 0
    env.robot_cell = None
    _put_robot(env, 4, 4, 0.0)
    env._update_visits()
    env._update_visits()  # still the same cell -> not a new visit
    assert env.visits[4, 4] == 1
    _put_robot(env, 4, 5, 0.0)
    env._update_visits()
    _put_robot(env, 4, 4, 0.0)
    env._update_visits()  # back again -> second visit
    assert env.visits[4, 4] == 2
    assert env.visits[4, 5] == 1


@pytest.mark.parametrize(
    "yaw, ahead_cell, left_cell",
    [
        (0.0, (4, 5), (5, 4)),  # facing +x: ahead = next column, left = next row (+y)
        (np.pi / 2, (5, 4), (4, 3)),  # facing +y: ahead = next row, left = previous column (-x)
    ],
)
def test_visit_window_turns_with_the_robot(yaw, ahead_cell, left_cell):
    env = NavEnv(visit_map=5)
    env.reset(seed=0)
    _put_robot(env, 4, 4, yaw)
    env.visits[:] = 0
    env.visits[ahead_cell] = VISIT_NORM  # -> 1.0
    env.visits[left_cell] = 1  # -> 1/3
    window = env._visit_window().reshape(5, 5)  # row 0 = farthest ahead, column 0 = farthest left
    assert window[1, 2] == pytest.approx(1.0)
    assert window[2, 1] == pytest.approx(1 / VISIT_NORM)
    assert window.sum() == pytest.approx(1.0 + 1 / VISIT_NORM)


def test_visit_window_is_zero_outside_the_arena():
    env = NavEnv(visit_map=5)
    env.reset(seed=0)
    _put_robot(env, 0, 0, 0.0)  # corner cell, facing +x
    env.visits[:] = VISIT_NORM  # every arena cell "visited"
    window = env._visit_window().reshape(5, 5)
    assert window[:, 4].sum() == 0  # 2 cells to the right = -y, outside
    assert window[4, :].sum() == 0  # 2 cells behind = -x, outside
    assert window[2, 2] == pytest.approx(1.0)


def test_explore_counts_stall_from_new_cells_not_from_the_path():
    env = NavEnv(visit_map=5, explore=True, reward={"explore": 2, "collision": -100})
    env.reset(seed=0)
    env.visits[:] = 0
    env.robot_cell = None
    bonus = []
    for col, best in [(4, 0.0), (5, 0.0), (4, 100.0)]:  # new, new, back (a path record, but no new cell)
        _put_robot(env, 4, col, 0.0)
        env.best_path_dist = best
        env.steps_since_record = 10
        env._update_visits()
        env._update_path_state()
        with_bonus = env._compute_reward()
        env.reward["explore"] = 0
        bonus.append((env.steps_since_record, with_bonus - env._compute_reward()))
        env.reward["explore"] = 2
    assert bonus == [(0, pytest.approx(2)), (0, pytest.approx(2)), (11, pytest.approx(0))]


def test_explore_stall_ends_at_its_own_limit():
    env = NavEnv(**STAGES[2], explore=True, reward={"collision": -100})
    env.reset(seed=3)
    env.steps_since_record = EXPLORE_STALL_LIMIT - 2
    ends = [env.step(np.zeros(2, dtype=np.float32))[2] for _ in range(2)]
    assert ends == [False, True]
    assert env.outcome == "stall"
    assert abs(worst_stall_cost(REWARD, EXPLORE_STALL_LIMIT)) < 100
