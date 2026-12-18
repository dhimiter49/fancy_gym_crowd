"""Single-environment Gymnasium adapter for the batched JAX crowd navigation.

MP_PyTorch and fancy_gym's black-box wrappers exchange NumPy arrays with the
environment. This adapter keeps one JAX state on the selected device and
converts actions and results at that boundary. It is intended for compatibility
with movement primitives, not for batched training; use :class:`CrowdNavJax`
directly for device-resident batches.
"""

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import jax.numpy as jnp
import numpy as np

from .config import CrowdNavConfig
from .core import CrowdNavState
from .env import CrowdNavJax


class CrowdNavJaxEnv(gym.Env):
    """Expose one JAX crowd-navigation environment as a Gymnasium environment.

    Args:
        mode: ``"const"``, ``"static"``, or ``"multi"``.
        n_crowd: Number of uncontrolled crowd members/obstacles.
        n_agents: Number of controlled agents in multi-agent mode.
        config: Optional prebuilt configuration. When supplied, other config
            keyword arguments are not allowed. ``auto_reset`` is always disabled
            because Gymnasium and its ``TimeLimit`` wrapper manage episode end.
        device: Optional JAX device used by the native batch wrapper.
        **config_kwargs: Additional :class:`CrowdNavConfig` fields.

    Multi-agent actions and observations are flattened in agent-major order to
    match the legacy inter-crowd Gymnasium interface. The native
    :class:`CrowdNavJax` API remains structured as ``[batch, agents, ...]``.
    Observation bounds are finite and conservative. Constant-crowd relative
    position bounds include the maximum drift over an episode, since those
    crowd members can leave the arena.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "const",
        n_crowd: Optional[int] = None,
        n_agents: int = 1,
        config: Optional[CrowdNavConfig] = None,
        device=None,
        **config_kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            if config_kwargs.pop("auto_reset", False):
                raise ValueError("CrowdNavJaxEnv manages reset through Gymnasium")
            if n_crowd is None:
                n_crowd = 0 if mode == "multi" else 6
            config = CrowdNavConfig(
                mode=mode,
                n_crowd=n_crowd,
                n_agents=n_agents,
                auto_reset=False,
                **config_kwargs,
            )
        else:
            if (
                mode != "const"
                or n_crowd is not None
                or n_agents != 1
                or config_kwargs
            ):
                raise ValueError(
                    "pass either config or mode/n_crowd/n_agents/config keywords"
                )
            config = replace(config, auto_reset=False)

        self.config = config
        self._jax_env = CrowdNavJax(config, num_envs=1, device=device)
        self._state: Optional[CrowdNavState] = None
        self.desired_position = None

        dtype = np.float64 if config.dtype == "float64" else np.float32
        action_bound = (
            config.agent_max_vel if config.velocity_control else config.max_acc
        )
        action_shape = (
            (config.n_agents * 2,) if config.mode == "multi" else (2,)
        )
        self.action_space = spaces.Box(
            low=-action_bound,
            high=action_bound,
            shape=action_shape,
            dtype=dtype,
        )
        observation_shape = (
            (config.n_agents * self._jax_env.observation_dim,)
            if config.mode == "multi"
            else (self._jax_env.observation_dim,)
        )
        observation_low, observation_high = self._observation_bounds()
        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            shape=observation_shape,
            dtype=dtype,
        )

    def _observation_bounds(self):
        """Finite bounds with a small pad for float32 round-off."""
        config = self.config
        width, height = config.width, config.height
        half_width, half_height = width / 2.0, height / 2.0
        agent_vel = config.agent_max_vel
        crowd_vel = config.crowd_max_vel
        drift = (
            crowd_vel * config.dt * config.max_episode_steps
            if config.mode == "const"
            else 0.0
        )
        crowd_x = width + drift
        crowd_y = height + drift

        def repeat(values, count):
            return np.tile(np.asarray(values, dtype=np.float64), count)

        if config.mode == "multi":
            if config.sequence_obs:
                per_agent_low = np.concatenate((
                    [-half_width, -half_height, -agent_vel, -agent_vel],
                    [-width, -height, 0.0, 0.0],
                    repeat(
                        [-width, -height, -agent_vel, -agent_vel],
                        config.n_agents - 1,
                    ),
                    [config.agent_radius],
                ))
                per_agent_high = np.concatenate((
                    [half_width, half_height, agent_vel, agent_vel],
                    [width, height, 0.0, 0.0],
                    repeat(
                        [width, height, agent_vel, agent_vel],
                        config.n_agents - 1,
                    ),
                    [config.agent_radius],
                ))
            else:
                per_agent_low = np.concatenate((
                    [-width, -height],
                    repeat([-width, -height], config.n_agents - 1),
                    [-agent_vel, -agent_vel],
                    repeat(
                        [-agent_vel, -agent_vel], config.n_agents - 1
                    ),
                    np.zeros(4),
                ))
                per_agent_high = np.concatenate((
                    [width, height],
                    repeat([width, height], config.n_agents - 1),
                    [agent_vel, agent_vel],
                    repeat([agent_vel, agent_vel], config.n_agents - 1),
                    [width, width, height, height],
                ))
            low = np.tile(per_agent_low, config.n_agents)
            high = np.tile(per_agent_high, config.n_agents)
        elif config.mode == "const" and config.sequence_obs:
            low = np.concatenate((
                [-half_width, -half_height, -agent_vel, -agent_vel],
                [-width, -height, -agent_vel, -agent_vel],
                repeat(
                    [-crowd_x, -crowd_y, -crowd_vel, -crowd_vel],
                    config.n_crowd,
                ),
            ))
            high = np.concatenate((
                [half_width, half_height, agent_vel, agent_vel],
                [width, height, agent_vel, agent_vel],
                repeat(
                    [crowd_x, crowd_y, crowd_vel, crowd_vel], config.n_crowd
                ),
            ))
        elif config.mode == "const":
            low = np.concatenate((
                repeat([-crowd_x, -crowd_y], config.n_crowd + 1),
                [-agent_vel, -agent_vel],
                repeat([-crowd_vel, -crowd_vel], config.n_crowd),
                np.zeros(4),
            ))
            high = np.concatenate((
                repeat([crowd_x, crowd_y], config.n_crowd + 1),
                [agent_vel, agent_vel],
                repeat([crowd_vel, crowd_vel], config.n_crowd),
                [width, width, height, height],
            ))
        elif config.sequence_obs:
            low = np.concatenate((
                [-half_width, -half_height],
                [-width, -height],
                repeat([-width, -height], config.n_crowd),
                [-agent_vel, -agent_vel],
            ))
            high = np.concatenate((
                [half_width, half_height],
                [width, height],
                repeat([width, height], config.n_crowd),
                [agent_vel, agent_vel],
            ))
        else:
            low = np.concatenate((
                repeat([-width, -height], config.n_crowd + 1),
                [-agent_vel, -agent_vel],
                np.zeros(4),
            ))
            high = np.concatenate((
                repeat([width, height], config.n_crowd + 1),
                [agent_vel, agent_vel],
                [width, width, height, height],
            ))
        return low - 1e-6, high + 1e-6

    @property
    def dt(self) -> float:
        return self.config.dt

    @property
    def state(self) -> CrowdNavState:
        """The batched JAX state (with a leading dimension of one)."""
        if self._state is None:
            raise RuntimeError("reset() must be called before accessing state")
        return self._state

    def _format_observation(self, observation) -> np.ndarray:
        observation = np.asarray(observation)[0]
        if self.config.mode == "multi":
            observation = observation.reshape(-1)
        return observation.astype(self.observation_space.dtype, copy=False)

    @staticmethod
    def _info_value(value):
        value = np.asarray(value)
        if value.ndim > 0 and value.shape[0] == 1:
            value = value[0]
        if value.ndim == 0:
            return value.item()
        return value

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed, options=options)
        if seed is None:
            seed = int(self.np_random.integers(0, 2 ** 31 - 1))
        self._state, observation = self._jax_env.reset(seed=int(seed))
        return self._format_observation(observation), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=self.action_space.dtype)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"expected action shape {self.action_space.shape}, got {action.shape}"
            )
        if self.config.mode == "multi":
            action = action.reshape(1, self.config.n_agents, 2)
        else:
            action = action.reshape(1, 2)

        self._state, observation, reward, terminated, truncated, info = (
            self._jax_env.step(self.state, jnp.asarray(action))
        )
        info = {key: self._info_value(value) for key, value in info.items()}
        if self.config.mode == "multi":
            info["rewards"] = np.asarray(reward[0]).copy()
            scalar_reward = float(np.asarray(reward).sum())
        else:
            scalar_reward = float(np.asarray(reward[0]))

        return (
            self._format_observation(observation),
            scalar_reward,
            bool(np.asarray(terminated)[0]),
            bool(np.asarray(truncated)[0]),
            info,
        )

    @property
    def current_pos(self) -> np.ndarray:
        positions = np.asarray(self.state.agent_pos[0]).copy()
        return positions.reshape(-1) if self.config.mode == "multi" else positions[0]

    @property
    def current_vel(self) -> np.ndarray:
        velocities = np.asarray(self.state.agent_vel[0]).copy()
        return velocities.reshape(-1) if self.config.mode == "multi" else velocities[0]

    @property
    def goal_pos(self) -> np.ndarray:
        goals = np.asarray(self.state.goal_pos[0]).copy()
        return goals.reshape(-1) if self.config.mode == "multi" else goals[0]

    @property
    def wall_dist(self) -> np.ndarray:
        positions = np.asarray(self.state.agent_pos[0])
        half_width = self.config.width / 2.0
        half_height = self.config.height / 2.0
        distances = np.stack(
            (
                half_width - positions[:, 0],
                half_width + positions[:, 0],
                half_height - positions[:, 1],
                half_height + positions[:, 1],
            ),
            axis=-1,
        )
        return distances.reshape(-1) if self.config.mode == "multi" else distances[0]

    @property
    def crowd_pos_vel(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.state.crowd_pos[0]).copy(),
            np.asarray(self.state.crowd_vel[0]).copy(),
        )

    def _optimal_time(self, position, velocity, goal) -> float:
        config = self.config
        distance = np.linalg.norm(goal - position)
        speed = np.linalg.norm(velocity)
        time_to_max_vel = (config.agent_max_vel - speed) / config.max_acc
        time_to_stop = speed / config.max_acc
        dist_to_max_acc = (
            speed * time_to_max_vel + 0.5 * config.max_acc * time_to_max_vel ** 2
        )
        dist_to_stop = (
            speed * time_to_stop - 0.5 * config.max_acc * time_to_stop ** 2
        )
        stopping_time = config.agent_max_vel / config.max_acc
        stopping_distance = (
            config.agent_max_vel * stopping_time
            - 0.5 * config.max_acc * stopping_time ** 2
        )

        if dist_to_stop >= distance:
            return float(time_to_stop)
        if dist_to_max_acc + stopping_distance > distance:
            a = config.max_acc
            b = 2.0 * speed
            c = 0.5 * speed ** 2 / config.max_acc - distance
            discriminant = b ** 2 - 4.0 * a * c
            t_acc = (-b + discriminant ** 0.5) / (2.0 * a)
            return float(2.0 * t_acc + speed / config.max_acc)

        t_acc = (config.agent_max_vel - speed) / config.max_acc
        t_dec = config.agent_max_vel / config.max_acc
        t_const = (
            distance
            - t_acc * speed
            - 0.5 * config.max_acc * t_acc ** 2
            - config.agent_max_vel * t_dec
            + 0.5 * config.max_acc * t_dec ** 2
        ) / config.agent_max_vel
        return float(t_acc + t_dec + t_const)

    @property
    def optimal_time(self) -> float:
        positions = np.asarray(self.state.agent_pos[0])
        velocities = np.asarray(self.state.agent_vel[0])
        goals = np.asarray(self.state.goal_pos[0])
        return max(
            self._optimal_time(position, velocity, goal)
            for position, velocity, goal in zip(positions, velocities, goals)
        )

    def set_des_position(self, position) -> None:
        """Store a desired position for black-box interface compatibility.

        The current JAX reward does not include the optional legacy intrinsic
        reward associated with this value.
        """
        self.desired_position = None if position is None else np.asarray(position).copy()

    def render(self):
        raise NotImplementedError("rendering is not implemented for crowd_nav_jax")

    def close(self):
        self._state = None
        super().close()
