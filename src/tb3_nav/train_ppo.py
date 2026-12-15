"""Train PPO (Stable-Baselines3) on NavEnv.

Every run gets its own folder:
    runs/<run_name>/
        tb/              TensorBoard logs
        checkpoints/     model saved every --save-freq steps
        best_model.zip   best model according to the evaluation
        final_model.zip  model after the last step
        config.json      all settings of the run (args, curriculum, PPO hyperparameters)
        plots/training.png, metrics.csv   training curves (plot_run.py, made at the end)

Curriculum: training starts on STAGES[0] and moves to the next stage when BOTH
    - the env steps reached the stage's start (--stage-starts, the MINIMUM start), and
    - the success rate of the last STATS_WINDOW training episodes is >= --advance-success.
If a stage lasts --stage-force-factor times its planned length (next start - its start), the move is
forced. Every stage change (step, reason, success rate) is saved in config.json.
Evaluation always runs on the last stage (the target task), so eval/* is comparable over time.

--max-minutes stops the training after that wall time (final_model.zip is saved as usual);
--timesteps stays the upper limit of env steps.

Usage (same as: python -m tb3_nav.train_ppo ...):
    tb3-train --timesteps 1000000 --n-envs 4
    tensorboard --logdir runs
"""

import argparse
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from tb3_nav.make_scene import ROOT
from tb3_nav.nav_env import NavEnv, REWARD, visit_map_size
from tb3_nav.plot_run import plot_run

RUNS_DIR = ROOT / "runs"

# Curriculum stages: keyword arguments of NavEnv.set_difficulty(), from easy to the target task.
# n_obstacles is a (min, max) range drawn per episode; maze/rooms ignore it.
STAGES = [
    dict(mode="random", n_obstacles=(0, 3), min_dist_cells=2, max_steps=500),
    dict(mode="random", n_obstacles=(3, 7), min_dist_cells=3, max_steps=1000),
    dict(mode="random", n_obstacles=(7, 12), min_dist_cells=5, max_steps=1000),
    # rooms 2x more often than random blocks
    dict(
        mode=("random", "rooms", "rooms"),
        n_obstacles=(7, 12),
        min_dist_cells=5,
        max_steps=1500,
    ),
    # mazes join (paths up to ~30 m)
    dict(
        mode=("random", "rooms", "rooms", "maze", "maze"),
        n_obstacles=(7, 12),
        min_dist_cells=5,
        max_steps=2500,
    ),
]
STAGE_STARTS = [
    0,
    500_000,
    1_000_000,
    2_500_000,
    8_000_000,
]  # minimum starts of a long run; short runs give --stage-starts
STATS_WINDOW = (
    100  # recent training episodes used for the curriculum and the logged outcome rates
)
ADVANCE_SUCCESS = 0.5  # success rate over STATS_WINDOW episodes needed to move to the next stage
STAGE_FORCE_FACTOR = 3.0  # a stage longer than this x its planned length moves on anyway

# PPO hyperparameters. Change one at a time and compare runs in TensorBoard
# (every run saves its settings to runs/<run_name>/config.json).
PPO_KWARGS = dict(
    learning_rate=3e-4,  # SB3 default; lower (1e-4) if the reward curve jumps around a lot
    n_steps=2048,  # steps collected PER ENV before each update (4 envs -> 8192 steps per update)
    batch_size=256,  # minibatch size, should divide n_steps * n_envs
    n_epochs=10,  # passes over the collected data per update
    # One env step = 0.05 s. The goal is often 200-400 steps away; with 0.99 a reward 400 steps
    # ahead is worth 0.99^400 = 2%, with 0.995 it is 13%, so the goal bonus still matters.
    gamma=0.995,
    gae_lambda=0.95,  # bias/variance trade-off of the advantage estimate (SB3 default)
    clip_range=0.2,  # max policy change per update (SB3 default)
    ent_coef=0.005,  # small bonus for random actions, so the policy doesn't settle on "stand still" too early
    vf_coef=0.5,
    max_grad_norm=0.5,
    # 42 inputs (36 LiDAR rays + 6) - bigger than the default 64x64 network
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
)


# PPO settings that can be changed from the command line, also when continuing a saved model.
# (net_arch can't: the saved weights must fit the network.)
PPO_OVERRIDES = dict(
    learning_rate=float,
    n_steps=int,
    batch_size=int,
    n_epochs=int,
    gamma=float,
    gae_lambda=float,
    clip_range=float,
    ent_coef=float,
    vf_coef=float,
    max_grad_norm=float,
)


def effective_ppo(model: PPO) -> dict:
    """PPO hyperparameters the model really trains with (after loading / overrides)."""
    values = {k: getattr(model, k) for k in PPO_OVERRIDES}
    values["clip_range"] = float(model.clip_range(1.0))  # stored as a schedule
    values["policy_kwargs"] = model.policy_kwargs
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on NavEnv.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="total env steps (default: 200000)",
    )
    parser.add_argument(
        "--n-envs", type=int, default=4, help="parallel environments (default: 4)"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="run folder name (default: date and time)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RUNS_DIR,
        help="folder for all runs (default: runs/)",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=50_000,
        help="checkpoint every N env steps (default: 50000)",
    )
    # Evaluation runs on the hardest stage (up to 1500 steps per episode), so not too often
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=50_000,
        help="evaluate every N env steps (default: 50000)",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="episodes per evaluation (default: 10)",
    )
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="continue training this model .zip instead of starting from scratch",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=None,
        help="train the whole run on this one curriculum stage (index into STAGES, -1 = last), "
        "no stage changes; useful for short fine-tuning runs",
    )
    parser.add_argument(
        "--reward",
        nargs="*",
        default=[],
        metavar="NAME=VALUE",
        help=f"change reward weights, e.g. --reward goal=100 time=0 (names: {', '.join(REWARD)})",
    )
    parser.add_argument(
        "--stage-starts",
        type=int,
        nargs="+",
        default=None,
        help="minimum env step where each stage of STAGES starts (default: STAGE_STARTS)",
    )
    parser.add_argument(
        "--advance-success",
        type=float,
        default=ADVANCE_SUCCESS,
        help=f"training success rate over the last {STATS_WINDOW} episodes needed for the next stage "
        f"(default: {ADVANCE_SUCCESS})",
    )
    parser.add_argument(
        "--stage-force-factor",
        type=float,
        default=STAGE_FORCE_FACTOR,
        help="force the next stage when a stage lasts this x its planned length "
        f"(default: {STAGE_FORCE_FACTOR})",
    )
    parser.add_argument(
        "--visit-map",
        type=int,
        default=None,
        help="memory: visit-map window side (odd, e.g. 5; 0 = off). Default: off for a new model, "
        "the one of --init-model when continuing",
    )
    parser.add_argument(
        "--explore",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="unknown map: the stall counter uses new cells instead of the path around the walls "
        "(see NavEnv). Default: off for a new model, the setting of --init-model when continuing",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop the training after this wall time and save final_model.zip (default: no limit)",
    )
    # PPO hyperparameters: override PPO_KWARGS (new model) or the values stored in --init-model
    ppo = parser.add_argument_group(
        "PPO hyperparameters (default: PPO_KWARGS, or the values in --init-model)"
    )
    for name, typ in PPO_OVERRIDES.items():
        ppo.add_argument("--" + name.replace("_", "-"), type=typ, default=None)
    return parser.parse_args()


def parse_reward(items: list[str]) -> dict:
    """['goal=100', 'time=0'] -> {'goal': 100.0, 'time': 0.0}; a bad name stops the run before it starts."""
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in REWARD or not value:
            raise SystemExit(
                f"bad --reward {item!r}, use NAME=VALUE with NAME in {list(REWARD)}"
            )
        out[name] = float(value)
    return out


class CurriculumCallback(BaseCallback):
    """Moves all training envs to the next stage when it may start and the robot is good enough.

    Next stage when the env steps (of this run) >= its start in `starts` AND the last `window`
    training episodes of the current stage are all there with a success rate >= advance_success.
    Forced when the current stage has lasted force_factor x its planned length (next start - own start).
    Every change is kept in self.changes: {stage, step, reason ("success" / "forced"), success_rate}.
    """

    def __init__(
        self,
        stages: list[dict],
        starts: list[int],
        window: int,
        advance_success: float = ADVANCE_SUCCESS,
        force_factor: float = STAGE_FORCE_FACTOR,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        if len(stages) != len(starts):
            raise ValueError(f"one start step per stage: {len(stages)} stages, {len(starts)} starts")
        if list(starts) != sorted(starts) or starts[0] != 0:
            raise ValueError(f"stage starts must begin with 0 and grow: {starts}")
        if force_factor < 1:
            raise ValueError(f"force_factor must be >= 1, got {force_factor}")
        self.stages = stages
        self.starts = starts
        self.advance_success = advance_success
        self.force_factor = force_factor
        self.stage = 0
        self.stage_began = 0  # step (of this run) where the current stage started
        self.successes = deque(maxlen=window)  # episodes of the current stage only
        self.changes = []
        self.offset = 0

    def _on_training_start(self) -> None:
        self.offset = self.num_timesteps  # 0 for a new model, e.g. 16M when continuing

    def _on_step(self) -> bool:
        # A VecEnv resets finished envs by itself; info of the done step is still the last step's info
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.successes.append(float(info["is_success"]))
        success_rate = float(np.mean(self.successes)) if self.successes else 0.0
        if self.successes:
            self.logger.record("curriculum/success_rate", success_rate)

        reason = self._advance_reason(self.num_timesteps - self.offset, success_rate)
        if reason:
            step = self.num_timesteps - self.offset
            self.stage += 1
            self.stage_began = step
            self.changes.append(
                dict(stage=self.stage, step=step, reason=reason, success_rate=round(success_rate, 3))
            )
            self.training_env.env_method("set_difficulty", **self.stages[self.stage])
            self.successes.clear()
            if self.verbose:
                print(
                    f"\n[curriculum] step {step} -> stage {self.stage} ({reason}, "
                    f"success {success_rate:.0%}): {self.stages[self.stage]}"
                )

        self.logger.record("curriculum/stage", self.stage)
        return True

    def _advance_reason(self, step: int, success_rate: float) -> str | None:
        """'success' / 'forced' if the run should move to the next stage now, else None."""
        if self.stage + 1 >= len(self.stages):
            return None
        next_start = self.starts[self.stage + 1]
        planned = next_start - self.starts[self.stage]
        window_full = len(self.successes) == self.successes.maxlen
        if step >= next_start and window_full and success_rate >= self.advance_success:
            return "success"
        if step - self.stage_began >= self.force_factor * planned and step >= next_start:
            return "forced"
        return None


class WallClockLimitCallback(BaseCallback):
    """Stops the training (learn() returns normally) when the wall time passes the deadline."""

    def __init__(self, deadline: float, verbose: int = 1):
        super().__init__(verbose)
        self.deadline = deadline  # time.monotonic() value
        self.stopped = False

    def _on_step(self) -> bool:
        if time.monotonic() >= self.deadline:
            self.stopped = True
            if self.verbose:
                print(f"\n[time limit] stopping at step {self.num_timesteps}")
            return False
        return True


class EpisodeStatsCallback(BaseCallback):
    """Logs how the recent training episodes ended.

    Logged to TensorBoard (over the last `window` finished episodes):
        episode/collision_rate     share of episodes that ended with a collision
        episode/stall_rate         share of episodes ended because the robot stopped making progress
        episode/timeout_rate       share of episodes that ran out of steps
        episode/min_obstacle_dist  mean of the closest distance to an obstacle per episode [m]
    """

    def __init__(self, window: int, verbose: int = 0):
        super().__init__(verbose)
        self.outcomes = deque(
            maxlen=window
        )  # "goal" / "collision" / "stall" / "timeout" per episode
        self.min_dists = deque(maxlen=window)  # closest obstacle distance per episode

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.outcomes.append(info["outcome"])
                self.min_dists.append(info["min_obstacle_dist"])

        if self.outcomes:
            for outcome in ("collision", "stall", "timeout"):
                rate = np.mean([o == outcome for o in self.outcomes])
                self.logger.record(f"episode/{outcome}_rate", float(rate))
            self.logger.record(
                "episode/min_obstacle_dist", float(np.mean(self.min_dists))
            )
        return True


def main() -> None:
    t_start = time.monotonic()  # --max-minutes counts from here (env setup included)
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime("ppo_%Y%m%d_%H%M%S")
    run_dir = args.out / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        # never overwrite the models / logs of an earlier run
        raise SystemExit(
            f"Run folder {run_dir} already exists, choose another --run-name"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run folder: {run_dir}")

    if args.stage is not None:
        stages, stage_starts = (
            [STAGES[args.stage]],
            [0],
        )  # one fixed stage for the whole run
    else:
        stages, stage_starts = STAGES, args.stage_starts or STAGE_STARTS
    overrides = {
        k: getattr(args, k) for k in PPO_OVERRIDES if getattr(args, k) is not None
    }
    reward = parse_reward(args.reward)
    init_model = args.init_model

    # Visit map (memory): the env must give the model exactly the inputs it was built for
    visit_map = args.visit_map or 0
    explore = bool(args.explore)
    if init_model:
        old_model = PPO.load(init_model, device="cpu")
        model_visit_map = visit_map_size(old_model.observation_space.shape[0])
        if args.explore is None:
            explore = getattr(old_model, "explore", False)
        if args.visit_map is not None and visit_map != model_visit_map:
            raise SystemExit(
                f"{init_model} has visit map {model_visit_map or 'off'}, can't change it to --visit-map {visit_map}"
            )
        visit_map = model_visit_map
    env_kwargs = dict(reward=reward, visit_map=visit_map, explore=explore)

    print(f"Reward: { ({**REWARD, **reward}) }  (changed: {reward or 'nothing'})")
    print(f"Visit map: {f'{visit_map}x{visit_map}' if visit_map else 'off'}")
    print(f"Explore (stall counted from new cells): {'on' if explore else 'off'}")
    curriculum = CurriculumCallback(
        stages,
        starts=stage_starts,
        window=STATS_WINDOW,
        advance_success=args.advance_success,
        force_factor=args.stage_force_factor,
    )  # made before the envs: bad --stage-starts stop the run right away

    # Training envs: each in its own process (MuJoCo + Python LiDAR are CPU-bound).
    # make_vec_env wraps every env in a Monitor, so episode reward / length show up in the logs.
    vec_env_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = make_vec_env(
        NavEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={**stages[0], **env_kwargs},
        vec_env_cls=vec_env_cls,
    )

    # Separate env for evaluation on the target task,
    # different seed so it sees other maps than training
    eval_env = make_vec_env(
        NavEnv,
        n_envs=1,
        seed=args.seed + 1000,
        env_kwargs={**STAGES[-1], **env_kwargs},
    )

    # Callbacks count calls of env.step() on the VecEnv, one call = n_envs env steps,
    # so the frequencies are divided by n_envs to stay in env steps.
    callbacks = [
        CheckpointCallback(
            save_freq=max(args.save_freq // args.n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        ),
        EvalCallback(
            eval_env,
            n_eval_episodes=args.eval_episodes,
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            best_model_save_path=str(run_dir),
            log_path=str(run_dir / "eval"),
            deterministic=True,
            warn=False,
        ),  # train env is Subproc, eval env Dummy - that's fine here
        curriculum,
        EpisodeStatsCallback(window=STATS_WINDOW),
    ]
    time_limit = None
    if args.max_minutes is not None:
        time_limit = WallClockLimitCallback(t_start + 60 * args.max_minutes)
        callbacks.append(time_limit)

    if init_model:
        # Continue: weights, optimizer state and the step counter come from the file.
        # PPO hyperparameters are also taken from the file (not from PPO_KWARGS),
        # except the ones given on the command line (set before the model is rebuilt).
        model = PPO.load(
            init_model,
            env=train_env,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            **overrides,
        )
        model.set_random_seed(args.seed)
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            seed=args.seed,
            verbose=1,
            tensorboard_log=str(run_dir / "tb"),
            **{**PPO_KWARGS, **overrides},
        )

    # Saved inside the model .zip: the benchmark and the player build the same stall input from it
    model.explore = explore

    # Save all settings of this run, so runs can be compared and repeated later.
    # "ppo" = the values the model really trains with, "ppo_overrides" = what was changed by hand.
    config = dict(
        args=vars(args),
        stages=stages,
        stage_starts=stage_starts,  # minimum starts, the stage changes are in "stage_changes"
        stats_window=STATS_WINDOW,
        advance_success=args.advance_success,
        stage_force_factor=args.stage_force_factor,
        max_minutes=args.max_minutes,
        ppo=effective_ppo(model),
        ppo_overrides=overrides,
        start_timesteps=model.num_timesteps,
        reward={**REWARD, **reward},
        reward_overrides=reward,
        visit_map=visit_map,
        explore=explore,
    )
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2, default=str))
    print(f"PPO: {config['ppo']}  (changed: {overrides or 'nothing'})")

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=init_model is None,
    )
    model.save(run_dir / "final_model")
    print(f"Saved: {run_dir / 'final_model.zip'}")

    # What happened during the run: stage changes and why the training stopped
    config.update(
        stage_changes=curriculum.changes,
        end_timesteps=model.num_timesteps,
        stopped_by="max_minutes" if time_limit and time_limit.stopped else "timesteps",
        wall_minutes=round((time.monotonic() - t_start) / 60, 1),
    )
    config_path.write_text(json.dumps(config, indent=2, default=str))
    print(
        f"Stopped by {config['stopped_by']} at step {model.num_timesteps} "
        f"after {config['wall_minutes']} min; stage changes: {curriculum.changes}"
    )

    train_env.close()
    eval_env.close()

    print(f"Saved: {plot_run(run_dir)}")


if __name__ == "__main__":  # required by SubprocVecEnv (new processes import this file)
    main()
