"""Flappy Bird observation inspection, heuristic expert verification, and BC data collection.

Uses `gymnasium.make("FlappyBird-v0", use_lidar=False)` to:
  1. Programmatically inspect and verify the 12-feature observation vector.
  2. Verify a Markovian physics-based heuristic expert that consistently clears > 100 pipes
     across 10 test episodes.
  3. Collect 15,000 (s_t, a_t) Behavioral Cloning pairs with recoverable off-policy
     exploration perturbations (DART-style: perturb execution when recoverable so
     episodes reach steady-state multi-pipe flight while exercising recovery states,
     and always record clean expert labels pi*(s_t)).
  4. Save the dataset to `results/flappy_dataset.csv` and log metadata.

Usage:
    python -m src.flappy_collect --smoke
    python -m src.flappy_collect
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import flappy_bird_gymnasium  # noqa: F401  # Registers FlappyBird-v0 with Gymnasium
import gymnasium as gym
import numpy as np
import pandas as pd
from flappy_bird_gymnasium.envs import constants as fb_const
from flappy_bird_gymnasium.envs.flappy_bird_env import FlappyBirdEnv

import config
from src.utils import (
    ensure_dir,
    save_dataframe_csv,
    set_all_seeds,
    setup_logger,
    to_relative_posix,
    track_duration,
    update_experiment_metadata,
)

logger = setup_logger(__name__)

# Verified programmatically from FlappyBirdEnv._get_observation_features():
# pipes are sorted ascending by horizontal x position, normalized by screen_width (288)
# and screen_height (512); player_y by 512, vel_y by PLAYER_MAX_VEL_Y (10), rot by 90.
FLAPPY_FEATURE_NAMES: list[str] = [
    "pipe0_x",
    "pipe0_top_y",
    "pipe0_bottom_y",
    "pipe1_x",
    "pipe1_top_y",
    "pipe1_bottom_y",
    "pipe2_x",
    "pipe2_top_y",
    "pipe2_bottom_y",
    "player_y",
    "player_vel_y",
    "player_rot",
]

# Environment geometry constants (verified against FlappyBirdEnv at runtime)
SCREEN_WIDTH: float = float(fb_const.BACKGROUND_WIDTH)         # 288.0
SCREEN_HEIGHT: float = float(fb_const.BACKGROUND_HEIGHT)       # 512.0
PLAYER_X: float = float(int(fb_const.BACKGROUND_WIDTH * 0.2))  # 57.0
PLAYER_WIDTH: float = float(fb_const.PLAYER_WIDTH)             # 34.0
PLAYER_HEIGHT: float = float(fb_const.PLAYER_HEIGHT)           # 24.0
PLAYER_FLAP_ACC: float = float(fb_const.PLAYER_FLAP_ACC)       # -9.0
PLAYER_ACC_Y: float = float(fb_const.PLAYER_ACC_Y)             # +1.0
PLAYER_MAX_VEL_Y: float = float(fb_const.PLAYER_MAX_VEL_Y)     # +10.0
PIPE_WIDTH: float = float(fb_const.PIPE_WIDTH)                 # 52.0
PIPE_VEL_X: float = float(fb_const.PIPE_VEL_X)                 # -4.0
GROUND_Y: float = float(fb_const.BACKGROUND_HEIGHT * 0.79)     # 404.48
# Rightmost x where a pipe still overlaps player's left edge: x + PIPE_WIDTH > PLAYER_X
PIPE_CLEAR_X: float = PLAYER_X - PIPE_WIDTH                    # 5.0


def inspect_flappy_observation_space(seed: int = 42) -> dict[str, Any]:
    """Programmatically verify the 12-feature FlappyBird-v0 observation layout."""
    env = gym.make(config.FLAPPY_CONFIG["env_id"], use_lidar=config.FLAPPY_CONFIG["use_lidar"])
    try:
        obs, info = env.reset(seed=seed)
        obs_arr = np.asarray(obs, dtype=np.float32)
        unwrapped = env.unwrapped

        # Verify source-level layout assumptions against runtime environment attributes.
        obs_shape = tuple(int(d) for d in obs_arr.shape)
        if obs_shape != (12,):
            raise RuntimeError(f"Expected 12-feature observation vector, got shape {obs_shape}")

        obs_method_src = inspect.getsource(FlappyBirdEnv._get_observation_features)
        expected_tokens = ["pipes[0][0]", "pipes[1][0]", "pipes[2][0]", "pos_y", "vel_y", "rot"]
        missing_tokens = [tok for tok in expected_tokens if tok not in obs_method_src]
        if missing_tokens:
            raise RuntimeError(
                f"FlappyBirdEnv observation layout changed; missing tokens: {missing_tokens}"
            )

        player_x_runtime = float(getattr(unwrapped, "_player_x", PLAYER_X))
        screen_w_runtime = float(getattr(unwrapped, "_screen_width", SCREEN_WIDTH))
        screen_h_runtime = float(getattr(unwrapped, "_screen_height", SCREEN_HEIGHT))
        ground_y_runtime = float(getattr(unwrapped, "_ground", {}).get("y", GROUND_Y))
        normalize_runtime = bool(getattr(unwrapped, "_normalize_obs", True))

        summary: dict[str, Any] = {
            "env_id": config.FLAPPY_CONFIG["env_id"],
            "use_lidar": config.FLAPPY_CONFIG["use_lidar"],
            "obs_shape": list(obs_shape),
            "action_space_n": int(env.action_space.n),
            "feature_names": FLAPPY_FEATURE_NAMES,
            "normalize_obs": normalize_runtime,
            "geometry": {
                "screen_width": screen_w_runtime,
                "screen_height": screen_h_runtime,
                "player_x": player_x_runtime,
                "player_width": PLAYER_WIDTH,
                "player_height": PLAYER_HEIGHT,
                "pipe_width": PIPE_WIDTH,
                "ground_y": ground_y_runtime,
            },
            "sample_initial_obs": {
                name: round(float(val), 5)
                for name, val in zip(FLAPPY_FEATURE_NAMES, obs_arr, strict=True)
            },
            "initial_info": info,
        }

        logger.info(
            "Verified FlappyBird-v0 obs space: shape=%s, actions=%d, normalize=%s, "
            "player_x=%.1f, ground_y=%.2f",
            obs_shape,
            env.action_space.n,
            normalize_runtime,
            player_x_runtime,
            ground_y_runtime,
        )
        for idx, (name, val) in enumerate(zip(FLAPPY_FEATURE_NAMES, obs_arr, strict=True)):
            logger.info("  obs[%2d] %-16s = %.5f", idx, name, float(val))
        return summary
    finally:
        env.close()


def _parse_obs_state(
    obs: np.ndarray,
) -> tuple[list[tuple[float, float, float]], float, float]:
    """Decode normalized 12D observation into visible real pipes, player_y, and player_vel_y."""
    pipes = [
        (float(obs[0]) * SCREEN_WIDTH, float(obs[1]) * SCREEN_HEIGHT, float(obs[2]) * SCREEN_HEIGHT),
        (float(obs[3]) * SCREEN_WIDTH, float(obs[4]) * SCREEN_HEIGHT, float(obs[5]) * SCREEN_HEIGHT),
        (float(obs[6]) * SCREEN_WIDTH, float(obs[7]) * SCREEN_HEIGHT, float(obs[8]) * SCREEN_HEIGHT),
    ]
    # Filter out off-screen placeholder pipes encoded as (screen_width, 0, screen_height).
    real_pipes = [
        (px, pt, pb)
        for (px, pt, pb) in pipes
        if not (px >= SCREEN_WIDTH - 0.1 and pt <= 0.1 and pb >= SCREEN_HEIGHT - 0.1)
    ]
    y = float(obs[9]) * SCREEN_HEIGHT
    vy = float(obs[10]) * PLAYER_MAX_VEL_Y
    return real_pipes, y, vy


def _simulate_trajectory_safe(
    pipes: list[tuple[float, float, float]],
    y: float,
    vy: float,
    first_action: int,
    margin: float = 8.0,
    horizon: int = 60,
) -> bool:
    """Roll out deterministic Flappy Bird vertical physics from `obs` alone.

    Checks whether taking `first_action` now and then following a conservative
    lower-gap clearance rule avoids all visible pipes and the ground over
    `horizon` frames. Purely Markovian (uses only current observation values).
    """
    cur_pipes = list(pipes)
    for t in range(horizon):
        if t == 0:
            action = first_action
        else:
            active_bot = GROUND_Y - 14.0
            for px, _, pb in cur_pipes:
                if px > PIPE_CLEAR_X:
                    active_bot = pb
                    break
            next_vy = min(vy + PLAYER_ACC_Y, PLAYER_MAX_VEL_Y)
            next_y = y + next_vy
            action = (
                1
                if (next_y + PLAYER_HEIGHT >= active_bot - margin or next_y + PLAYER_HEIGHT >= GROUND_Y - 6.0)
                else 0
            )

        vy = PLAYER_FLAP_ACC if action == 1 else min(vy + PLAYER_ACC_Y, PLAYER_MAX_VEL_Y)
        y += vy
        cur_pipes = [(px + PIPE_VEL_X, pt, pb) for (px, pt, pb) in cur_pipes]

        if y + PLAYER_HEIGHT >= GROUND_Y - 1.0:
            return False
        for px, pt, pb in cur_pipes:
            if px < PLAYER_X + PLAYER_WIDTH and px + PIPE_WIDTH > PLAYER_X:
                if y < pt + 1.0 or y + PLAYER_HEIGHT > pb - 1.0:
                    return False
    return True


def heuristic_expert_action(obs: np.ndarray) -> int:
    """Purely Markovian heuristic expert policy pi*(s_t) -> {0: no-flap, 1: flap}.

    Targets the lower-middle of the active pipe gap while verifying lookahead
    collision safety across visible pipes so steep high->low pipe drops never
    cause upper-pipe collisions.
    """
    real_pipes, y, vy = _parse_obs_state(obs)

    active_pipes = [p for p in real_pipes if p[0] > PIPE_CLEAR_X]
    if active_pipes:
        _, _, pb = active_pipes[0]
        target_y = pb - 36.0
        # When the next pipe drops significantly lower, fly closer to the lower lip.
        if len(active_pipes) >= 2 and active_pipes[1][2] > pb + 30.0:
            target_y = pb - 28.0
    else:
        target_y = 220.0

    next_y = y + min(vy + PLAYER_ACC_Y, PLAYER_MAX_VEL_Y)
    desired = 1 if next_y > target_y else 0

    safe_0 = _simulate_trajectory_safe(real_pipes, y, vy, 0, margin=8.0) or _simulate_trajectory_safe(
        real_pipes, y, vy, 0, margin=3.0
    )
    safe_1 = _simulate_trajectory_safe(real_pipes, y, vy, 1, margin=8.0) or _simulate_trajectory_safe(
        real_pipes, y, vy, 1, margin=3.0
    )

    if desired == 1:
        return 1 if safe_1 else (0 if safe_0 else 1)
    return 0 if safe_0 else (1 if safe_1 else 0)


def verify_expert_agent(
    n_episodes: int = 10,
    min_pipes: int = 100,
    score_limit: int = 150,
    base_seed: int = 100,
) -> dict[str, Any]:
    """Verify the heuristic expert clears > min_pipes consistently on n_episodes."""
    scores: list[int] = []
    steps_list: list[int] = []

    for ep in range(n_episodes):
        env = gym.make(
            config.FLAPPY_CONFIG["env_id"],
            use_lidar=config.FLAPPY_CONFIG["use_lidar"],
            score_limit=score_limit,
        )
        try:
            obs, _ = env.reset(seed=base_seed + ep)
            steps = 0
            score = 0
            while steps < config.FLAPPY_CONFIG["max_steps_per_episode"]:
                action = heuristic_expert_action(obs)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                score = int(info.get("score", score))
                if terminated or truncated:
                    break
            scores.append(score)
            steps_list.append(steps)
        finally:
            env.close()

    scores_arr = np.asarray(scores, dtype=np.float64)
    result = {
        "n_episodes": n_episodes,
        "score_limit": score_limit,
        "min_required_pipes": min_pipes,
        "scores": scores,
        "mean_score": round(float(scores_arr.mean()), 2),
        "std_score": round(float(scores_arr.std(ddof=1)) if n_episodes > 1 else 0.0, 2),
        "min_score": int(scores_arr.min()),
        "max_score": int(scores_arr.max()),
        "all_above_threshold": bool(scores_arr.min() > min_pipes),
        "mean_steps": round(float(np.mean(steps_list)), 1),
    }

    logger.info(
        "Expert verification (%d eps, limit=%d): scores=%s | mean=%.1f ± %.1f | min=%d",
        n_episodes,
        score_limit,
        scores,
        result["mean_score"],
        result["std_score"],
        result["min_score"],
    )
    if not result["all_above_threshold"]:
        raise RuntimeError(
            f"Heuristic expert failed > {min_pipes} pipes check: min_score={result['min_score']}"
        )
    return result


def collect_flappy_dataset(
    target_samples: int = 15_000,
    exploration_noise_rate: float = 0.05,
    output_path: Path = config.FLAPPY_DATASET_PATH,
    seed: int = 42,
    episode_score_cap: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collect (s_t, a_t) Behavioral Cloning dataset with recoverable off-policy noise.

    Why recoverable exploration matters in Flappy Bird:
      Unconditional per-frame random action flips terminate episodes around pipe 1–2
      (~66 frames), starving the dataset of steady-state multi-pipe observations
      where pipe1/pipe2 are populated. Instead, with probability `exploration_noise_rate`,
      we execute the flipped action `1 - expert_act` whenever the lookahead physics
      check confirms the perturbation is recoverable (DART-style safe noise injection),
      while ALWAYS recording the clean expert label `a_t = heuristic_expert_action(s_t)`.
      Capping each episode at `episode_score_cap` pipes guarantees diverse episode starts
      AND full steady-state multi-pipe state coverage.
    """
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    rows: list[np.ndarray] = []
    labels: list[int] = []
    episode_ids: list[int] = []
    was_perturbed_flags: list[int] = []

    ep_idx = 0
    ep_scores: list[int] = []
    ep_lengths: list[int] = []
    n_perturbed_steps = 0

    with track_duration() as timer:
        while len(labels) < target_samples:
            env = gym.make(
                config.FLAPPY_CONFIG["env_id"],
                use_lidar=config.FLAPPY_CONFIG["use_lidar"],
                score_limit=episode_score_cap,
            )
            try:
                obs, _ = env.reset(seed=seed + 1000 + ep_idx)
                score = 0
                steps = 0
                while len(labels) < target_samples and steps < config.FLAPPY_CONFIG["max_steps_per_episode"]:
                    expert_act = heuristic_expert_action(obs)
                    # Record clean expert supervision (s_t, pi*(s_t)).
                    rows.append(np.asarray(obs, dtype=np.float32).copy())
                    labels.append(int(expert_act))
                    episode_ids.append(ep_idx)

                    # Inject recoverable off-policy perturbations to visit recovery states
                    # without causing premature pipe-1 episode termination.
                    perturb = False
                    env_act = expert_act
                    if rng.random() < exploration_noise_rate:
                        real_pipes, y, vy = _parse_obs_state(obs)
                        if _simulate_trajectory_safe(
                            real_pipes, y, vy, 1 - expert_act, margin=2.0, horizon=30
                        ):
                            perturb = True
                            env_act = 1 - expert_act
                            n_perturbed_steps += 1

                    was_perturbed_flags.append(int(perturb))

                    obs, _, terminated, truncated, info = env.step(env_act)
                    score = int(info.get("score", score))
                    steps += 1
                    if terminated or truncated:
                        break
                ep_scores.append(score)
                ep_lengths.append(steps)
                ep_idx += 1
            finally:
                env.close()

    X_mat = np.vstack(rows).astype(np.float32)
    df = pd.DataFrame(X_mat, columns=FLAPPY_FEATURE_NAMES)
    df["action"] = np.asarray(labels, dtype=np.int64)
    df["episode_id"] = np.asarray(episode_ids, dtype=np.int64)
    df["env_perturbed"] = np.asarray(was_perturbed_flags, dtype=np.int64)

    ensure_dir(output_path.parent)
    save_dataframe_csv(df, output_path, append=False)

    n_total = len(df)
    n_flap = int((df["action"] == 1).sum())
    n_no_flap = int((df["action"] == 0).sum())
    flap_rate = n_flap / max(n_total, 1)

    stats: dict[str, Any] = {
        "output_path": to_relative_posix(output_path),
        "n_samples": n_total,
        "n_features": len(FLAPPY_FEATURE_NAMES),
        "feature_names": FLAPPY_FEATURE_NAMES,
        "exploration_noise_rate": exploration_noise_rate,
        "exploration_mode": "recoverable_off_policy_dart",
        "episode_score_cap": episode_score_cap,
        "n_perturbed_env_steps": n_perturbed_steps,
        "n_episodes_collected": ep_idx,
        "mean_collection_episode_score": round(float(np.mean(ep_scores)), 2) if ep_scores else 0.0,
        "mean_collection_episode_steps": round(float(np.mean(ep_lengths)), 1) if ep_lengths else 0.0,
        "class_distribution": {
            "no_flap_0_count": n_no_flap,
            "flap_1_count": n_flap,
            "no_flap_0_pct": round(100.0 * (1.0 - flap_rate), 2),
            "flap_1_pct": round(100.0 * flap_rate, 2),
        },
        "collection_time_sec": timer["elapsed_sec"],
    }

    logger.info(
        "Collected %d frames across %d episodes (mean_score=%.1f, mean_steps=%.1f) in %.2fs -> %s | "
        "Class dist: no-flap(0)=%d (%.2f%%), flap(1)=%d (%.2f%%) | perturbed_steps=%d",
        n_total,
        ep_idx,
        stats["mean_collection_episode_score"],
        stats["mean_collection_episode_steps"],
        timer["elapsed_sec"],
        output_path,
        n_no_flap,
        100.0 * (1.0 - flap_rate),
        n_flap,
        100.0 * flap_rate,
        n_perturbed_steps,
    )
    return df, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect FlappyBird-v0, verify heuristic expert (>100 pipes), and collect BC data."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke verification (3 expert episodes, 1,500 frames).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override target number of frames to collect (default: 15,000).",
    )
    parser.add_argument(
        "--noise-rate",
        type=float,
        default=None,
        help="Recoverable off-policy exploration perturbation probability (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    obs_info = inspect_flappy_observation_space(seed=args.seed)

    if args.smoke:
        expert_stats = verify_expert_agent(
            n_episodes=3,
            min_pipes=config.FLAPPY_CONFIG["expert_min_pipes"],
            score_limit=120,
            base_seed=100,
        )
        target = args.samples or config.SMOKE_CONFIG["flappy_target_samples"]
        out_path = config.RESULTS_DIR / "flappy_dataset_smoke.csv"
    else:
        expert_stats = verify_expert_agent(
            n_episodes=config.FLAPPY_CONFIG["expert_test_episodes"],
            min_pipes=config.FLAPPY_CONFIG["expert_min_pipes"],
            score_limit=150,
            base_seed=100,
        )
        target = args.samples or config.FLAPPY_CONFIG["target_samples"]
        out_path = config.FLAPPY_DATASET_PATH

    noise_rate = (
        args.noise_rate
        if args.noise_rate is not None
        else float(config.FLAPPY_CONFIG["exploration_noise_rate"])
    )
    _, collect_stats = collect_flappy_dataset(
        target_samples=target,
        exploration_noise_rate=noise_rate,
        output_path=out_path,
        seed=args.seed,
    )

    if not args.smoke:
        update_experiment_metadata(
            "flappy_collection",
            {
                "observation_space": obs_info,
                "expert_verification": expert_stats,
                "dataset": collect_stats,
            },
        )


if __name__ == "__main__":
    main()
