"""Vectorised interface for :class:`CrowdNavigationORCAMultiEnv`.

In the multi agent crowd navigation environment a single world is shared by
several agents that are all driven by the same policy and that all run their own
sub-episode. From the perspective of a learning algorithm this is exactly a
vectorised environment: ``n_envs = 1 + n_policy_crowd`` independent sample
sources, whose observations, actions, rewards and dones have the usual
single-environment shapes. Every sample is handled independently, the batch of a
rollout simply contains ``rollout_steps * n_envs`` samples instead of
``rollout_steps`` samples.

Usage with stable-baselines3 style vector env wrappers::

    from fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env import (
        CrowdNavigationMultiAgentVecEnv, make_multi_agent_vec_env
    )

    venv = make_multi_agent_vec_env('fancy/CrowdNavigationORCAMultiVel-v0')
    obs = venv.reset()          # (n_envs, obs_dim)
    obs, rewards, dones, infos = venv.step(actions)   # (n_envs, ...) each

Usage with the TrustRegionProjections sampler (a single line change, the sampler,
the policy, the buffer and the update code stay untouched)::

    # trust_region_projections/sampling/trajectory_sampler.py
    from fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env import (
        CrowdNavigationMultiAgentVecEnv
    )
    # vec_env_fun = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec_env_fun = CrowdNavigationMultiAgentVecEnv

Keep ``n_envs = 1`` in the config: the number of parallel sample sources is
defined by the world (``1 + n_policy_crowd``) and not by the number of
environment copies. ``n_training_samples`` keeps its usual meaning (samples per
sample source), so the number of samples per iteration grows by the number of
policy driven agents.

Movement primitive policies (``fancy_ProDMP/CrowdNavigationORCAMultiVel-v0``, ...)
output movement primitive parameters instead of raw actions. For those use
:class:`fancy_gym.envs.classic_control.crowd_navigation.mp_multi_agent_vec_env.MPMultiAgentCrowdVecEnv`,
which decodes the parameters with one movement primitive instance per agent::

    from fancy_gym.envs.classic_control.crowd_navigation.mp_multi_agent_vec_env import (
        MPMultiAgentCrowdVecEnv
    )
    vec_env_fun = MPMultiAgentCrowdVecEnv
"""
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np

try:  # stable-baselines3 style vector env, used by TrustRegionProjections
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv as _BaseVecEnv
except ImportError:  # pragma: no cover - minimal duck typed fallback
    class _BaseVecEnv:
        def __init__(self, num_envs, observation_space, action_space):
            self.num_envs = num_envs
            self.observation_space = observation_space
            self.action_space = action_space

        def step_async(self, actions):
            raise NotImplementedError

        def step_wait(self):
            raise NotImplementedError

        def step(self, actions):
            self.step_async(actions)
            return self.step_wait()

        def reset(self):
            raise NotImplementedError

        def close(self):
            pass


def _unwrap_env(env: gym.Env) -> gym.Env:
    """Remove every gym wrapper to get to the crowd navigation world."""
    node = env
    for _ in range(64):
        child = getattr(node, "env", None)
        if child is None:
            return node
        node = child
    return node


class CrowdNavigationMultiAgentVecEnv(_BaseVecEnv):
    """Vector env over a single shared crowd navigation world.

    Sub-environment ``i`` is the controlled agent ``i`` of the world (``0`` is the
    ego agent, the others are the policy driven crowd members). Each of them runs
    its own sub-episode.

    Two behaviours are supported, selected with ``agent_reset_mode`` of the
    environment (``gym.make(env_id, agent_reset_mode=...)``):

    * ``"immediate"`` — when a sub-episode terminates or is truncated,
      that agent is respawned at a new position and its transition is reported as
      done, the world and all other agents keep running. This is the usual
      vectorised environment behaviour and the one to use for collecting samples.
    * ``"episode_end"`` (default of the environment) — a finished agent is *not*
      repositioned: it stops acting
      (its action is ignored, velocity zero, it stays a static obstacle) and reports
      ``done=True`` exactly once, then ``reward=0``/``done=False`` until every
      agent of the world finished. Only then the whole world restarts. Use this to
      render/evaluate a scene without agents teleporting around, and note that the
      frozen columns keep producing (constant, unrewarded) samples — see
      ``flat_active_mask()`` / ``info["active"]`` to filter them out.

    Args:
        env_fns: List of environment factories as for ``DummyVecEnv``. Only the
            first one is instantiated, as all sample sources share one world.
        max_episode_steps: Time limit of a single agent's sub-episode, defaults to
            ``MAX_EPISODE_STEPS`` of the environment.
        render_mode: render mode forwarded to the environment
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], gym.Env]],
        max_episode_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
        **kwargs,
    ):
        if len(env_fns) < 1:
            raise ValueError("CrowdNavigationMultiAgentVecEnv needs at least one env_fn")
        self.env_fns = list(env_fns)
        env = self.env_fns[0]()
        time_limit = None
        if isinstance(env, gym.wrappers.TimeLimit):
            time_limit = env
        elif isinstance(env, gym.Wrapper):
            wrapped = env
            while isinstance(wrapped, gym.Wrapper):
                if isinstance(wrapped, gym.wrappers.TimeLimit):
                    time_limit = wrapped
                wrapped = wrapped.env
        self.env = _unwrap_env(env)
        if not hasattr(self.env, "step_multi"):
            raise TypeError(
                "CrowdNavigationMultiAgentVecEnv requires an environment with a "
                "multi agent interface (e.g. CrowdNavigationORCAMultiEnv), got "
                f"{type(self.env).__name__}."
            )

        self.agent_reset_mode = getattr(self.env, "agent_reset_mode", "immediate")
        self.world_episodes = 0
        # True on the step at which all agents finished and the world restarted
        self.world_episode_end = False
        # one boolean row per world step, aligned with the flattened sample batch
        self.active_history: List[np.ndarray] = []
        self.num_envs = self.env.n_controlled_agents
        if max_episode_steps is None:
            if time_limit is not None:
                max_episode_steps = time_limit._max_episode_steps
            else:
                max_episode_steps = getattr(self.env, "MAX_EPISODE_STEPS", None)
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        super().__init__(
            num_envs=self.num_envs,
            observation_space=self.env.observation_space,
            action_space=self.env.action_space,
        )

        self.buf_obs = np.zeros(
            (self.num_envs,) + self.env.observation_space.shape,
            dtype=self.env.observation_space.dtype
        )
        self.buf_rews = np.zeros(self.num_envs, dtype=np.float64)
        self.buf_dones = np.zeros(self.num_envs, dtype=bool)
        self.buf_infos: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self.reset_infos: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self.actions: Optional[np.ndarray] = None

        self._episode_returns = np.zeros(self.num_envs)
        self._episode_lengths = np.zeros(self.num_envs, dtype=int)
        self._t_start = time.time()
        self._seeds: List[Optional[int]] = [None] * self.num_envs
        self._options: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._last_observations = None

    # ------------------------------------------------------------------ #
    # VectorEnv interface
    # ------------------------------------------------------------------ #
    def reset(self) -> np.ndarray:
        seed = self._seeds[0] if self._seeds else None
        options = self._options[0] if self._options else None
        options = options if options else None
        _, info = self.env.reset(seed=seed, options=options)
        self.reset_infos = [
            dict(info) for _ in range(self.num_envs)
        ]
        self._seeds = [None] * self.num_envs
        self._options = [{} for _ in range(self.num_envs)]
        self.buf_obs = self._all_observations()
        self._episode_returns = np.zeros(self.num_envs)
        self._episode_lengths = np.zeros(self.num_envs, dtype=int)
        self._t_start = time.time()
        self.world_episode_end = False
        self.reset_active_history()
        self._on_world_reset()
        self.buf_obs = self._format_observations(self.buf_obs)
        self._last_observations = self.buf_obs.copy()
        return self.buf_obs.copy()

    def step_async(self, actions: np.ndarray):
        self.actions = np.asarray(actions, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Hooks for derived environments
    # ------------------------------------------------------------------ #
    def _world_actions(self, actions: np.ndarray) -> np.ndarray:
        """Map the action batch of the vector env to the world's raw commands.

        For the step based environments the policy action *is* the raw action of the
        controlled agent, so the batch is passed through unchanged. Derived vector
        envs decode a different action space here, e.g. movement primitive
        parameters that are turned into per agent velocity commands
        (see :class:`MPMultiAgentCrowdVecEnv`).
        """
        return actions

    def _format_observation(
        self, agent_idx: int, observation: np.ndarray
    ) -> np.ndarray:
        """Adapt the observation of one agent, e.g. to add a time feature.

        The raw world returns the step based observation of the multi agent format.
        Derived vector envs can append features here that the wrapped single agent
        environment provides, see :class:`MPMultiAgentCrowdVecEnv` and its
        ``TimeAwareObservation`` feature.
        """
        return observation

    def _format_observations(self, observations: np.ndarray) -> np.ndarray:
        """Apply :meth:`_format_observation` to a batch of observations."""
        return np.stack([
            self._format_observation(i, observations[i])
            for i in range(self.num_envs)
        ]).astype(np.asarray(observations).dtype)

    def _on_agent_reset(self, agent_idx: int) -> None:
        """Called whenever agent ``agent_idx`` starts a new sub-episode."""

    def _on_world_reset(self) -> None:
        """Called whenever the whole world starts a new episode."""

    def step_wait(
        self
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        actions = self.actions
        if actions is None:
            raise RuntimeError("step_wait called before step_async")
        actions = actions.reshape(self.num_envs, -1)

        observations, rewards, terminated, truncated, step_infos = self.env.step_multi(
            self._world_actions(actions)
        )
        observations = self._format_observations(observations)
        # time limit of every agent's own sub-episode, only for agents that still
        # run their sub-episode
        if self.max_episode_steps is not None:
            for i in range(self.num_envs):
                if self.env.is_active(i) and \
                        self.env.step_count(i) >= self.max_episode_steps:
                    truncated[i] = True
        self.buf_rews = np.array(rewards, dtype=np.float64)
        active = np.array([self.env.is_active(i) for i in range(self.num_envs)])
        # the flags describe the transition that was just produced: an agent that
        # ended its sub-episode within this step still contributed a valid sample
        self.active_history.append(active.copy())
        self._episode_returns += np.where(active, self.buf_rews, 0.)
        self._episode_lengths += active.astype(int)

        infos: List[Dict[str, Any]] = []
        for i in range(self.num_envs):
            info = dict(step_infos[i])
            done = bool(terminated[i]) or bool(truncated[i])
            self.buf_dones[i] = done
            if done:
                # terminal observation and time limit information as expected by
                # the usual vec env contracts (stable-baselines3 / TRP sampler)
                info["terminal_observation"] = np.asarray(
                    observations[i]
                ).astype(self.env.observation_space.dtype)
                info["TimeLimit.truncated"] = bool(truncated[i]) and not bool(
                    terminated[i]
                )
                info["is_success"] = bool(step_infos[i].get("is_success", False))
                info["episode"] = dict(
                    r=float(self._episode_returns[i]),
                    l=int(self._episode_lengths[i]),
                    t=round(time.time() - self._t_start, 6),
                )
                info["time_limit_reached"] = bool(truncated[i])
                self._episode_returns[i] = 0.
                self._episode_lengths[i] = 0
                if self.agent_reset_mode == "immediate":
                    # standard vec env behaviour: the finished agent immediately
                    # starts a new sub-episode at a new position
                    self._on_agent_reset(i)
                    self.buf_obs[i] = self._format_observation(
                        i, self.env.respawn_agent(i)
                    )
                    info["respawned"] = True
                else:
                    # the agent stops acting and keeps its position, the world and
                    # all other agents continue
                    self.buf_obs[i] = self._format_observation(
                        i, self.env.freeze_agent(i)
                    )
                    info["respawned"] = False
            else:
                self.buf_obs[i] = observations[i]
            infos.append(info)

        # in 'episode_end' mode nothing is repositioned until every agent finished,
        # then the whole world starts a new episode
        self.world_episode_end = False
        if self.agent_reset_mode != "immediate" and self.env.n_active == 0:
            self.world_episode_end = True
            self._on_world_reset()
            self.buf_obs = self._format_observations(self.env.respawn_all())
            self.world_episodes += 1
            for info in infos:
                info["world_episode_end"] = True
                info["respawned"] = True
        elif self.agent_reset_mode != "immediate":
            for info in infos:
                info["world_episode_end"] = False

        self.actions = None
        self._last_observations = self.buf_obs.copy()
        return (
            self.buf_obs.copy(),
            self.buf_rews.copy(),
            self.buf_dones.copy(),
            infos,
        )

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        self.step_async(actions)
        return self.step_wait()

    def close(self) -> None:
        self.env.close()

    def seed(self, seed: Optional[int] = None) -> List[Optional[int]]:
        if seed is not None:
            self._seeds = [seed] * self.num_envs
        return self._seeds

    def set_options(self, options: Optional[Union[Dict, List[Dict]]] = None):
        if options is None:
            options = {}
        if isinstance(options, dict):
            self._options = [options for _ in range(self.num_envs)]
        else:
            self._options = list(options)

    # ------------------------------------------------------------------ #
    # Access to the shared world
    # ------------------------------------------------------------------ #
    @property
    def active(self) -> np.ndarray:
        """Boolean ``(num_envs,)`` array, True for agents still in their episode."""
        return np.array([self.env.is_active(i) for i in range(self.num_envs)])

    def reset_active_history(self) -> None:
        """Forget the recorded per step activity flags."""
        self.active_history = []

    def active_mask(self) -> np.ndarray:
        """Recorded activity flags of the last ``T`` steps, shape ``(T, num_envs)``."""
        if len(self.active_history) == 0:
            return np.zeros((0, self.num_envs), dtype=bool)
        return np.stack(self.active_history)

    def flat_active_mask(self) -> np.ndarray:
        """Recorded activity flags flattened like the sample batch, ``(T * num_envs,)``.

        The order matches ``flatten_batch`` of the TRP sampler, i.e. the sample at
        index ``t * num_envs + i`` belongs to agent ``i`` at world step ``t``. Use it
        to drop (or zero the weight of) the steps of agents that already finished
        their sub-episode, e.g.

        >>> obs, rewards, dones, infos = venv.step(actions)     # in the rollout loop
        >>> mask = venv.flat_active_mask()                      # (T * num_envs,)
        """
        mask = self.active_mask()
        return mask.reshape(-1)

    def _all_observations(self) -> np.ndarray:
        # the world caches the observations of all agents of the current state, this
        # way observation buffers (e.g. the lidar frames) are advanced exactly once
        cached = getattr(self.env, "_last_obs", None)
        if cached is not None:
            return np.asarray(cached, dtype=self.env.observation_space.dtype)
        return np.stack([
            self.env._obs_for_controlled(i) for i in range(self.num_envs)
        ]).astype(self.env.observation_space.dtype)

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        """Attribute of the shared world, repeated for every sub-environment."""
        value = getattr(self.env, attr_name)
        return [value for _ in range(self.num_envs)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self.env, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs)\
            -> List[Any]:
        method = getattr(self.env, method_name)
        return [
            method(*method_args, **method_kwargs) for _ in range(self.num_envs)
        ]

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        # the world is unwrapped, wrappers are applied on top of the vec env
        return [isinstance(self.env, wrapper_class) for _ in range(self.num_envs)]

    def get_images(self) -> Sequence[Optional[np.ndarray]]:
        raise NotImplementedError

    def render(self, mode: Optional[str] = None):
        return self.env.render()


def make_multi_agent_vec_env(
    env_id: str = 'fancy/CrowdNavigationORCAMultiVel-v0',
    seed: Optional[int] = None,
    max_episode_steps: Optional[int] = None,
    **env_kwargs,
) -> CrowdNavigationMultiAgentVecEnv:
    """Create the multi agent crowd navigation vector env for a registered env id.

    Args:
        env_id: registered (fancy) gymnasium env id of a multi agent crowd
            navigation environment
        seed: seed of the world
        max_episode_steps: time limit of a single agent's sub-episode
        **env_kwargs: forwarded to the environment constructor

    Returns:
        The vector env, its ``num_envs`` is ``1 + n_policy_crowd``.
    """
    def _make_env():
        return gym.make(env_id, **env_kwargs)

    venv = CrowdNavigationMultiAgentVecEnv(
        [_make_env], max_episode_steps=max_episode_steps
    )
    if seed is not None:
        venv.seed(seed)
    return venv
