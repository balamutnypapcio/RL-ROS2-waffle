"""Callbacks of train_ppo, tested without training: a fake model gives the VecEnv and the logger."""

import time
from types import SimpleNamespace

import pytest

from tb3_nav.train_ppo import CurriculumCallback, WallClockLimitCallback

STAGES = [dict(level="easy"), dict(level="medium"), dict(level="hard")]
STARTS = [0, 1000, 3000]
WINDOW = 10


class FakeVecEnv:
    def __init__(self):
        self.calls = []

    def env_method(self, method_name, **kwargs):  # same signature as VecEnv.env_method
        self.calls.append((method_name, kwargs))


def make_callback(**kwargs) -> tuple[CurriculumCallback, FakeVecEnv]:
    env = FakeVecEnv()
    cb = CurriculumCallback(STAGES, STARTS, window=WINDOW, verbose=0, **kwargs)
    logger = SimpleNamespace(record=lambda *a, **k: None)
    cb.model = SimpleNamespace(get_env=lambda: env, logger=logger, num_timesteps=0)
    cb.num_timesteps = 0
    cb._on_training_start()
    return cb, env


def run(cb: CurriculumCallback, until: int, success: bool, every: int = 10) -> None:
    """Steps of 1 env up to `until`, one finished episode every `every` steps."""
    while cb.num_timesteps < until:
        cb.num_timesteps += 1
        done = cb.num_timesteps % every == 0
        cb.locals = dict(dones=[done], infos=[dict(is_success=success)])
        cb._on_step()


def test_no_stage_change_with_low_success():
    cb, env = make_callback(advance_success=0.5, force_factor=3.0)
    run(cb, until=2999, success=False)  # past stage 1's start, but never successful
    assert cb.stage == 0
    assert env.calls == []


def test_no_stage_change_before_the_start_even_with_high_success():
    cb, env = make_callback()
    run(cb, until=999, success=True)
    assert cb.stage == 0


def test_stage_change_with_high_success_once_the_window_is_full():
    cb, env = make_callback(advance_success=0.5)
    run(cb, until=1000, success=True)  # 100 episodes, window full
    assert cb.stage == 1
    assert env.calls == [("set_difficulty", STAGES[1])]
    assert cb.changes == [dict(stage=1, step=1000, reason="success", success_rate=1.0)]
    run(cb, until=2999, success=True)
    assert cb.stage == 1
    run(cb, until=3000, success=True)
    assert cb.stage == 2


def test_stage_change_needs_a_full_window_of_the_new_stage():
    env = FakeVecEnv()
    cb = CurriculumCallback(STAGES, [0, 1000, 1050], window=WINDOW, verbose=0)
    cb.model = SimpleNamespace(get_env=lambda: env, logger=SimpleNamespace(record=lambda *a, **k: None))
    cb.num_timesteps = 0
    cb._on_training_start()
    run(cb, until=1000, success=True)
    assert cb.stage == 1
    # the window starts empty in the new stage: past stage 2's start, but only 5 episodes of stage 1
    run(cb, until=1050, success=True)
    assert cb.stage == 1
    run(cb, until=1100, success=True)  # 10 episodes -> full
    assert cb.stage == 2


def test_stage_change_is_forced_after_the_factor():
    cb, env = make_callback(advance_success=0.5, force_factor=3.0)
    run(cb, until=2999, success=False)  # stage 0 planned 1000 steps -> forced at 3000
    assert cb.stage == 0
    run(cb, until=3000, success=False)
    assert cb.stage == 1
    assert cb.changes[-1]["reason"] == "forced"
    # stage 1 began at 3000, planned 2000 steps -> forced at 3000 + 6000
    run(cb, until=8999, success=False)
    assert cb.stage == 1
    run(cb, until=9000, success=False)
    assert cb.stage == 2
    run(cb, until=20000, success=True)  # last stage: nothing more to change
    assert cb.stage == 2 and len(env.calls) == 2


def test_bad_stage_starts_are_an_error():
    with pytest.raises(ValueError):
        CurriculumCallback(STAGES, [0, 1000], window=WINDOW)
    with pytest.raises(ValueError):
        CurriculumCallback(STAGES, [0, 3000, 1000], window=WINDOW)


def test_wall_clock_limit_stops_training():
    cb = WallClockLimitCallback(deadline=time.monotonic() + 3600, verbose=0)
    assert cb._on_step() is True and not cb.stopped
    cb = WallClockLimitCallback(deadline=time.monotonic() - 1, verbose=0)
    assert cb._on_step() is False and cb.stopped
