"""Unified tabletop simulation environments for LIBERO (MuJoCo) and RoboTwin 2.0."""

from .base import EnvConfig, Observation, TabletopEnv
from .libero_env import LiberoTabletopEnv
from .robotwin_env import RoboTwinTabletopEnv


def make_env(config: EnvConfig) -> TabletopEnv:
    if config.backend == "libero":
        return LiberoTabletopEnv(config)
    if config.backend == "robotwin":
        return RoboTwinTabletopEnv(config)
    raise ValueError(f"Unsupported backend '{config.backend}'. Use 'libero' or 'robotwin'.")


__all__ = [
    "EnvConfig",
    "Observation",
    "TabletopEnv",
    "LiberoTabletopEnv",
    "RoboTwinTabletopEnv",
    "make_env",
]
