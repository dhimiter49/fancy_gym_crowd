"""Movement primitive interface for the multi agent crowd navigation world.

:class:`CrowdNavigationMultiAgentVecEnv` exposes the ``1 + n_policy_crowd``
controlled agents of one world as sample sources and expects *raw* velocity
commands. A policy that was trained on a movement primitive environment
(``fancy_ProDMP/...``, ``fancy_ProMP/...``, ...) however outputs *movement
primitive parameters*, which the black box wrapper
(:class:`fancy_gym.black_box.black_box_wrapper.BlackBoxWrapper`) turns into a
trajectory for a single agent only.

This module closes that gap: every controlled agent gets its own trajectory
generator instance, so the same movement primitive action of the policy is
decoded into an individual velocity command per agent and the world can be
advanced with all of them at once.

The semantics of the black box are replicated exactly:

* one movement primitive instance per controlled agent, reset whenever the agent
  starts a new sub-episode,
* execution of the generated trajectory step by step, ``dt`` apart, with the
  same tracking controller as the black box,
* replanning whenever the black box would have stopped its trajectory execution,
  i.e. when ``replanning_schedule(pos, vel, obs, action, t)`` triggers, using
  ``init_time = t * dt`` so that the phase of the movement primitive continues.

Because the agents of one world share the time axis, all of them replan at the
same world step, which is exactly what the shared ``replanning_schedule`` of the
registered movement primitive environments does (``REPLAN_MOVING``).

Usage::

    from fancy_gym.envs.classic_control.crowd_navigation.mp_multi_agent_vec_env import (
        MPMultiAgentCrowdVecEnv
    )

    venv = MPMultiAgentCrowdVecEnv([
        lambda: gym.make('fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0',
                         n_policy_crowd=3, agent_reset_mode='immediate')
    ])
    obs = venv.reset()                       # (4, obs_dim)
    obs, rew, dones, infos = venv.step(actions)   # actions: (4, mp_action_dim)
"""
import copy
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from fancy_gym.black_box.black_box_wrapper import BlackBoxWrapper
from fancy_gym.black_box.controller.mpc_controller import MPCController
from fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env import (
    CrowdNavigationMultiAgentVecEnv,
)
from fancy_gym.utils.utils import get_numpy


def _walk_env_chain(env: gym.Env) -> List[gym.Env]:
    """All wrappers of an environment, outermost first."""
    chain: List[gym.Env] = []
    node = env
    while node is not None and len(chain) < 64:
        chain.append(node)
        node = getattr(node, "env", None)
    return chain


def _find_black_box(env: gym.Env) -> Optional[BlackBoxWrapper]:
    """The :class:`BlackBoxWrapper` of a (possibly wrapped) gym environment."""
    for node in _walk_env_chain(env):
        if isinstance(node, BlackBoxWrapper):
            return node
    return None


def is_movement_primitive_env(env: gym.Env) -> bool:
    """Whether the environment exposes movement primitive actions."""
    return _find_black_box(env) is not None


def _chain_repr(env: gym.Env) -> str:
    return " -> ".join(type(node).__name__ for node in _walk_env_chain(env))


def movement_primitive_vec_env(
    env: gym.Env, max_episode_steps: Optional[int] = None
) -> CrowdNavigationMultiAgentVecEnv:
    """Vector env for a crowd navigation environment, MP aware.

    Args:
        env: a crowd navigation environment with the multi agent interface, either
            step based or a movement primitive variant
        max_episode_steps: time limit of a single agent's sub-episode

    Returns:
        :class:`MPMultiAgentCrowdVecEnv` if ``env`` is a movement primitive
        environment, :class:`CrowdNavigationMultiAgentVecEnv` otherwise
    """
    if is_movement_primitive_env(env):
        vec_env_cls = MPMultiAgentCrowdVecEnv
    else:
        vec_env_cls = CrowdNavigationMultiAgentVecEnv
    return vec_env_cls([lambda: env], max_episode_steps=max_episode_steps)


class MPMultiAgentCrowdVecEnv(CrowdNavigationMultiAgentVecEnv):
    """Vector env over one crowd navigation world with movement primitive actions.

    Every controlled agent (the ego agent and the policy driven crowd members) owns
    one trajectory generator. The action of the vector env is the movement
    primitive parameter vector of the policy, which is decoded into a velocity
    command for each agent.

    Args:
        env_fns: factories of the *movement primitive* environment, e.g.
            ``lambda: gym.make('fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0')``.
            Only the first one is instantiated, as all sample sources share one
            world. Keep ``n_envs = 1`` in the sampler config, the number of sample
            sources is defined by the world (``1 + n_policy_crowd``).
        max_episode_steps: time limit of a single agent's sub-episode, defaults to
            the ``TimeLimit`` of the registered environment.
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
            raise ValueError("MPMultiAgentCrowdVecEnv needs at least one env_fn")
        if len(env_fns) > 1:
            warnings.warn(
                "MPMultiAgentCrowdVecEnv only instantiates the first env_fn, the "
                "sample sources are the agents of that single world. Set n_envs = 1 "
                "in the sampler config to avoid unused environment copies.",
                stacklevel=2,
            )
        outer_env = env_fns[0]()
        mp_env = _find_black_box(outer_env)
        if mp_env is None:
            raise TypeError(
                "MPMultiAgentCrowdVecEnv needs an environment with movement "
                "primitive actions, i.e. one registered in the `fancy_<MP>/` "
                "namespace such as 'fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0'."
                f"\nThe given environment contains no BlackBoxWrapper: "
                f"{_chain_repr(outer_env)}"
                "\nUse CrowdNavigationMultiAgentVecEnv, make_multi_agent_vec_env() or "
                "movement_primitive_vec_env() for step based environments such as "
                "'fancy/CrowdNavigationORCAMultiLiDARVel-v0'."
            )
        if not hasattr(mp_env, "traj_gen"):
            raise TypeError(
                "The BlackBoxWrapper of the given environment does not expose a "
                f"trajectory generator: {_chain_repr(outer_env)}"
            )
        if isinstance(getattr(mp_env, "tracking_controller", None), MPCController):
            pass  # one controller instance per agent, created below

        # the world of the movement primitive environment is the shared world
        super().__init__(
            [lambda: outer_env], max_episode_steps=max_episode_steps,
            render_mode=render_mode,
        )

        self.mp_env = mp_env
        self.duration = float(mp_env.duration)
        self.dt = float(mp_env.dt)
        self.do_replanning = bool(getattr(mp_env, "do_replanning", False))
        self.replanning_schedule = getattr(mp_env, "replanning_schedule", None)
        self.max_planning_times = float(getattr(mp_env, "max_planning_times", np.inf))
        self.tracking_controller = mp_env.tracking_controller
        self.mpc_control = isinstance(self.tracking_controller, MPCController)
        self.traj_gen_action_space = mp_env.traj_gen_action_space

        # the policy acts in the movement primitive parameter space of the black box
        self.action_space = mp_env.action_space
        self.observation_space = mp_env.observation_space
        self.mp_action_dim = int(np.prod(self.action_space.shape))
        self.raw_action_dim = int(np.prod(self.env.action_space.shape))

        # one movement primitive instance per controlled agent
        self.traj_gens = [
            copy.deepcopy(mp_env.traj_gen) for _ in range(self.num_envs)
        ]
        # the MPC tracking controller is stateful, every agent needs its own copy
        if self.mpc_control:
            self.controllers = [
                copy.deepcopy(self.tracking_controller) for _ in range(self.num_envs)
            ]
        else:
            self.controllers = [self.tracking_controller] * self.num_envs
        self.current_traj_steps = 0
        self.plan_steps = 0
        self._pos_traces: List[Optional[np.ndarray]] = [None] * self.num_envs
        self._vel_traces: List[Optional[np.ndarray]] = [None] * self.num_envs
        self._chunk_start = np.zeros(self.num_envs, dtype=int)
        self._fresh = np.ones(self.num_envs, dtype=bool)
        self._last_commands = np.zeros((self.num_envs, self.raw_action_dim))
        self._reset_mps()

    # ------------------------------------------------------------------ #
    # Movement primitive decoding
    # ------------------------------------------------------------------ #
    def _reset_mps(self) -> None:
        """Forget every trajectory, all agents replan on their next step."""
        self.current_traj_steps = 0
        self.plan_steps = 0
        self._pos_traces = [None] * self.num_envs
        self._vel_traces = [None] * self.num_envs
        self._chunk_start = np.zeros(self.num_envs, dtype=int)
        self._fresh = np.ones(self.num_envs, dtype=bool)
        self._last_commands = np.zeros((self.num_envs, self.raw_action_dim))
        self._agent_steps = np.zeros(self.num_envs, dtype=int)
        for traj_gen in self.traj_gens:
            traj_gen.reset()
        for controller in self.controllers:
            if isinstance(controller, MPCController):
                controller.flush()
                controller.braking_steps = 0
                controller.old_braking_flag = False

    def _on_world_reset(self) -> None:
        self._reset_mps()

    def _on_agent_reset(self, agent_idx: int) -> None:
        self._fresh[agent_idx] = True
        self._agent_steps[agent_idx] = 0
        self._pos_traces[agent_idx] = None
        self._vel_traces[agent_idx] = None
        self.traj_gens[agent_idx].reset()
        controller = self.controllers[agent_idx]
        if isinstance(controller, MPCController):
            controller.flush()
            controller.braking_steps = 0
            controller.old_braking_flag = False

    def _plan_agent(
        self,
        agent_idx: int,
        params: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        fresh: bool,
    ) -> None:
        """Generate the trajectory of one agent for the current movement primitive."""
        traj_gen = self.traj_gens[agent_idx]
        params = np.clip(
            np.asarray(params, dtype=np.float64).reshape(-1),
            np.asarray(self.traj_gen_action_space.low, dtype=np.float64),
            np.asarray(self.traj_gen_action_space.high, dtype=np.float64),
        )
        if fresh:
            traj_gen.reset()
        traj_gen.set_params(params)
        # continuing the phase on a replanning, starting a new one on a sub-episode
        init_time = np.array(
            0. if fresh or not self.do_replanning else self.current_traj_steps * self.dt
        )
        traj_gen.set_initial_conditions(
            init_time,
            np.asarray(pos, dtype=np.float64),
            np.asarray(vel, dtype=np.float64),
        )
        traj_gen.set_duration(self.duration, self.dt)
        self._pos_traces[agent_idx] = np.asarray(
            get_numpy(traj_gen.get_traj_pos()), dtype=np.float64
        )
        self._vel_traces[agent_idx] = np.asarray(
            get_numpy(traj_gen.get_traj_vel()), dtype=np.float64
        )
        self._chunk_start[agent_idx] = self.current_traj_steps
        self._fresh[agent_idx] = False

    def _exhausted(self, agent_idx: int) -> bool:
        """Whether the trajectory of an agent has no samples left."""
        trace = self._vel_traces[agent_idx]
        if trace is None:
            return True
        return self.current_traj_steps - int(self._chunk_start[agent_idx]) >= len(trace)

    def _replanning_due(self, poss: np.ndarray, vels: np.ndarray) -> np.ndarray:
        """Agents for which the black box would start a new planning step now."""
        due = np.zeros(self.num_envs, dtype=bool)
        if not self.do_replanning or self.replanning_schedule is None:
            return due
        if self.plan_steps >= self.max_planning_times:
            return due
        for agent_idx in range(self.num_envs):
            if not self.env.is_active(agent_idx):
                continue
            # the black box checks the schedule after every executed trajectory
            # step with `t = executed_steps`, i.e. with the time index of the step
            # that is about to be executed next
            due[agent_idx] = bool(self.replanning_schedule(
                np.asarray(poss[agent_idx], dtype=np.float64),
                np.asarray(vels[agent_idx], dtype=np.float64),
                np.asarray(self.buf_obs[agent_idx]),
                np.asarray(self._last_commands[agent_idx], dtype=np.float64),
                self.current_traj_steps,
            ))
        return due

    def _format_observation(
        self, agent_idx: int, observation: np.ndarray
    ) -> np.ndarray:
        """Append the progress within the sub-episode, as the black box does.

        ``make_bb`` wraps the environment in a ``TimeAwareObservation`` wrapper when
        the movement primitive replans, which appends ``t / max_episode_steps`` to
        the observation. The policy was trained on that augmented observation, so
        the multi agent world has to provide it for every agent as well.
        """
        if self.max_episode_steps is None:
            return np.asarray(observation)
        return np.append(
            np.asarray(observation),
            self._agent_steps[agent_idx] / self.max_episode_steps,
        )

    def _wall_dist(self, pos: np.ndarray) -> np.ndarray:
        """Distances to the four walls from the position of one agent."""
        w_border = float(self.env.W_BORDER)
        h_border = float(self.env.H_BORDER)
        return np.array([
            [w_border - pos[0], w_border + pos[0]],
            [h_border - pos[1], h_border + pos[1]],
        ]).flatten()

    def _neighbour_state(self, agent_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Positions and velocities of every member except ``agent_idx``."""
        member_idx = int(self.env._controlled_member_ids[agent_idx])
        poss = self.env._member_poss()
        vels = self.env._member_vels()
        keep = np.arange(len(poss)) != member_idx
        return np.asarray(poss[keep]), np.asarray(vels[keep])

    def _agent_command(self, agent_idx: int, index: int, pos: np.ndarray,
                       vel: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Raw action of one agent, i.e. the tracked command of its movement primitive."""
        pos_trace = self._pos_traces[agent_idx]
        vel_trace = self._vel_traces[agent_idx]
        controller = self.controllers[agent_idx]
        if isinstance(controller, MPCController):
            crowd_poss, crowd_vels = self._neighbour_state(agent_idx)
            step_action = controller.get_action(
                pos_trace[index:].copy(),
                vel_trace[index:].copy(),
                pos,
                vel,
                self._wall_dist(pos),
                (crowd_poss, crowd_vels),
                goal,
            )
            return np.asarray(step_action[0], dtype=np.float64).reshape(-1)
        return np.asarray(controller.get_action(
            pos_trace[index], vel_trace[index], pos, vel
        ), dtype=np.float64).reshape(-1)

    def _world_actions(self, actions: np.ndarray) -> np.ndarray:
        """Decode the movement primitive parameters into velocity commands."""
        actions = np.asarray(actions, dtype=np.float64).reshape(self.num_envs, -1)
        poss, vels, goals = self.env._controlled_state()
        due = self._replanning_due(poss, vels)

        commands = np.zeros((self.num_envs, self.raw_action_dim), dtype=np.float64)
        planned = False
        for agent_idx in range(self.num_envs):
            fresh = bool(self._fresh[agent_idx])
            if fresh or due[agent_idx] or self._exhausted(agent_idx):
                self._plan_agent(
                    agent_idx, actions[agent_idx], poss[agent_idx], vels[agent_idx],
                    fresh,
                )
                planned = True
            offset = self.current_traj_steps - int(self._chunk_start[agent_idx])
            index = min(max(offset, 0), len(self._vel_traces[agent_idx]) - 1)
            commands[agent_idx] = self._agent_command(
                agent_idx, index, poss[agent_idx], vels[agent_idx], goals[agent_idx]
            )
            if agent_idx == 0 and self.mpc_control:
                # the MPC of the ego agent reports its desired position, which is
                # only relevant for the intrinsic reward of the single agent task
                self.env.set_des_position(self._pos_traces[0][index])

        commands = np.clip(
            commands,
            np.asarray(self.env.action_space.low, dtype=np.float64),
            np.asarray(self.env.action_space.high, dtype=np.float64),
        )
        self._last_commands = commands.copy()
        self._agent_steps += self.env._active.astype(int)
        self.current_traj_steps += 1
        if planned:
            self.plan_steps += 1
        return commands

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def mp_phases(self) -> np.ndarray:
        """Current time of the movement primitive of every controlled agent."""
        return self.current_traj_steps * np.ones(self.num_envs)

    def reset(self) -> np.ndarray:
        observations = super().reset()
        self._reset_mps()
        return observations

    def render(self, mode: Optional[str] = None):
        """Draw the shared world, i.e. the ego agent and the whole crowd.

        ``BlackBoxWrapper.render`` only sets a flag that is evaluated inside its own
        trajectory execution loop. This vector env advances the world itself, so the
        flag would never be read and nothing would be drawn; render the world
        directly instead (the flag is still set for consistency).
        """
        if hasattr(self.mp_env, "do_render"):
            self.mp_env.do_render = True
        return self.env.render()


def make_mp_multi_agent_vec_env(
    env_id: str = 'fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0',
    seed: Optional[int] = None,
    max_episode_steps: Optional[int] = None,
    **env_kwargs,
) -> MPMultiAgentCrowdVecEnv:
    """Create the movement primitive multi agent crowd navigation vector env.

    Args:
        env_id: registered (fancy) gymnasium env id of a movement primitive variant
            of a multi agent crowd navigation environment
        seed: seed of the world
        max_episode_steps: time limit of a single agent's sub-episode
        **env_kwargs: forwarded to the environment constructor, e.g.
            ``n_policy_crowd`` and ``agent_reset_mode``

    Returns:
        The vector env, its ``num_envs`` is ``1 + n_policy_crowd``.
    """
    def _make_env():
        return gym.make(env_id, **env_kwargs)

    if env_id.split("/")[0] == "fancy":
        raise ValueError(
            f"'{env_id}' is the step based version of the environment, its actions "
            "are raw commands. Use make_multi_agent_vec_env() from "
            "fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env, or "
            "the movement primitive id, e.g. "
            f"'fancy_ProDMP/{env_id.split('/')[-1]}'."
        )

    venv = MPMultiAgentCrowdVecEnv(
        [_make_env], max_episode_steps=max_episode_steps
    )
    if seed is not None:
        venv.seed(seed)
    return venv
