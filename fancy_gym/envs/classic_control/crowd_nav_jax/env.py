"""Compiled batch interface for the JAX crowd-navigation environments."""

from typing import Optional

import jax
import jax.numpy as jnp

from .config import CrowdNavConfig
from .core import CrowdNavState, observe_single, reset_single, step_single


class CrowdNavJax:
    """A fixed-size batch of JAX crowd-navigation environments.

    Use :meth:`const`, :meth:`static`, or :meth:`multi_agent` to construct an
    environment. All dynamic inputs and outputs are JAX arrays and can remain
    on the selected accelerator. The first call to each method includes JIT
    compilation time.

    Args:
        config: Static environment configuration.
        num_envs: Number of independent environments to batch with ``vmap``.
        device: Optional JAX device. If omitted, JAX's default device is used.
    """

    def __init__(
        self,
        config: CrowdNavConfig,
        num_envs: int = 1,
        device: Optional[jax.Device] = None,
    ) -> None:
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if config.dtype == "float64" and not jax.config.jax_enable_x64:
            raise ValueError(
                "float64 state requires jax.config.update('jax_enable_x64', True)"
            )
        self.config = config
        self.num_envs = num_envs
        self.device = device

        self._reset_batch = jax.jit(
            jax.vmap(lambda key: reset_single(key, config))
        )
        self._step_batch = jax.jit(
            jax.vmap(lambda state, action: step_single(state, action, config))
        )
        self._observe_batch = jax.jit(
            jax.vmap(lambda state: observe_single(state, config))
        )
        self._reset_done_batch = jax.jit(
            lambda state, done: self._reset_done_impl(state, done)
        )

    @classmethod
    def const(
        cls,
        n_crowd: int = 6,
        num_envs: int = 1,
        device: Optional[jax.Device] = None,
        **kwargs,
    ) -> "CrowdNavJax":
        """Controlled agent with a constant-velocity uncontrolled crowd."""
        kwargs.setdefault("width", 20.0)
        kwargs.setdefault("height", 8.0)
        kwargs.setdefault("max_episode_steps", 100)
        config = CrowdNavConfig(mode="const", n_crowd=n_crowd, **kwargs)
        return cls(config, num_envs=num_envs, device=device)

    @classmethod
    def static(
        cls,
        n_crowd: int = 4,
        num_envs: int = 1,
        device: Optional[jax.Device] = None,
        **kwargs,
    ) -> "CrowdNavJax":
        """Controlled agent with static, non-moving obstacles."""
        kwargs.setdefault("width", 16.0)
        kwargs.setdefault("height", 16.0)
        kwargs.setdefault("max_episode_steps", 160)
        config = CrowdNavConfig(mode="static", n_crowd=n_crowd, **kwargs)
        return cls(config, num_envs=num_envs, device=device)

    @classmethod
    def multi_agent(
        cls,
        n_agents: int = 6,
        num_envs: int = 1,
        device: Optional[jax.Device] = None,
        **kwargs,
    ) -> "CrowdNavJax":
        """Crowd in which every member is controlled by the policy.

        Actions have shape ``[num_envs, n_agents, 2]`` and observations and
        per-agent rewards have shapes ``[num_envs, n_agents, obs_dim]`` and
        ``[num_envs, n_agents]`` respectively. Episode termination occurs when
        any agent collides, matching the legacy inter-crowd environment.
        """
        kwargs.setdefault("width", 20.0)
        kwargs.setdefault("height", 20.0)
        kwargs.setdefault("max_episode_steps", 100)
        config = CrowdNavConfig(
            mode="multi", n_agents=n_agents, n_crowd=0, **kwargs
        )
        return cls(config, num_envs=num_envs, device=device)

    @property
    def observation_dim(self) -> int:
        """Observation size per controlled agent (before batching)."""
        config = self.config
        if config.mode == "const":
            return 8 + 4 * config.n_crowd
        if config.mode == "static":
            return (6 if config.sequence_obs else 8) + 2 * config.n_crowd
        return (4 * config.n_agents + 5) if config.sequence_obs else (4 * config.n_agents + 4)

    @property
    def single_observation_shape(self):
        if self.config.mode == "multi":
            return self.config.n_agents, self.observation_dim
        return (self.observation_dim,)

    @property
    def single_action_shape(self):
        if self.config.mode == "multi":
            return self.config.n_agents, 2
        return (2,)

    @property
    def observation_shape(self):
        return (self.num_envs,) + self.single_observation_shape

    @property
    def action_shape(self):
        return (self.num_envs,) + self.single_action_shape

    @property
    def action_bound(self) -> float:
        """Absolute per-component action bound before norm clipping."""
        return (
            self.config.agent_max_vel
            if self.config.velocity_control
            else self.config.max_acc
        )

    def _put(self, value):
        return value if self.device is None else jax.device_put(value, self.device)

    def reset(self, seed: int = 0):
        """Reset the full batch and return ``(state, observations)``."""
        key = jax.random.PRNGKey(seed)
        keys = jax.random.split(key, self.num_envs)
        return self.reset_with_keys(keys)

    def reset_with_keys(self, keys: jax.Array):
        """Reset with one explicit PRNG key per environment."""
        if keys.shape != (self.num_envs, 2):
            raise ValueError(
                f"expected keys shape {(self.num_envs, 2)}, got {keys.shape}"
            )
        return self._reset_batch(self._put(keys))

    def step(self, state: CrowdNavState, actions: jax.Array):
        """Step the batch with actions of shape :attr:`action_shape`.

        Returns ``(next_state, observations, rewards, terminated, truncated,
        info)``. In const/static modes rewards have shape ``[num_envs]``; in
        multi-agent mode they have shape ``[num_envs, n_agents]``.
        """
        if actions.shape != self.action_shape:
            raise ValueError(
                f"expected actions shape {self.action_shape}, got {actions.shape}"
            )
        return self._step_batch(self._put(state), self._put(actions))

    def observe(self, state: CrowdNavState) -> jax.Array:
        """Compute batched observations without advancing the state."""
        return self._observe_batch(self._put(state))

    def _reset_done_impl(self, state: CrowdNavState, done: jax.Array):
        done = jnp.asarray(done, dtype=jnp.bool_)
        reset_keys = jax.vmap(lambda key: jax.random.split(key)[0])(state.key)
        reset_state, reset_observation = jax.vmap(
            lambda key: reset_single(key, self.config)
        )(reset_keys)
        current_observation = jax.vmap(
            lambda current: observe_single(current, self.config)
        )(state)

        def select(reset_value, current_value):
            mask = done
            while mask.ndim < reset_value.ndim:
                mask = mask[..., None]
            return jnp.where(mask, reset_value, current_value)

        state = jax.tree_util.tree_map(select, reset_state, state)
        observation = select(reset_observation, current_observation)
        return state, observation

    def reset_done(self, state: CrowdNavState, done: jax.Array):
        """Selectively reset finished environments in a batch.

        This is useful when ``auto_reset=False``. Observations for unfinished
        environments are recomputed from their unchanged state. With
        ``auto_reset=True``, :meth:`step` already performs this operation.
        """
        if done.shape != (self.num_envs,):
            raise ValueError(
                f"expected done shape {(self.num_envs,)}, got {done.shape}"
            )
        return self._reset_done_batch(self._put(state), self._put(done))
