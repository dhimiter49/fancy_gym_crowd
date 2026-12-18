"""Batched JAX crowd-navigation environments.

This package is optional: import it directly only after installing JAX. It is
intentionally not imported by ``fancy_gym.envs.classic_control`` so existing
NumPy-only installations remain unaffected.
"""

from .config import CrowdNavConfig
from .core import CrowdNavState, observe_single, reset_single, step_single
from .env import CrowdNavJax
from .gym_env import CrowdNavJaxEnv

__all__ = [
    "CrowdNavConfig",
    "CrowdNavState",
    "CrowdNavJax",
    "CrowdNavJaxEnv",
    "observe_single",
    "reset_single",
    "step_single",
]
