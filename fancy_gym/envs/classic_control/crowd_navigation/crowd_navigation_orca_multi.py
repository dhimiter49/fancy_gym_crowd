"""Crowd navigation with ORCA where the crowd is (partly) the trained agent itself.

The environment is identical to
:class:`fancy_gym.envs.classic_control.crowd_navigation.crowd_navigation_orca.CrowdNavigationORCAEnv`
with one difference: every member of the crowd is driven either by ORCA or by the
same policy that controls the ego agent. Members driven by the policy are *not*
controlled as extra action dimensions of a single MDP, they are separate
(potentially independent) instances of the same single agent task:

* every controlled agent (the ego agent is controlled agent ``0``) observes the
  world in the exact same ego-centric observation format,
* every controlled agent receives its own action, in the same action space as the
  ego agent,
* every controlled agent obtains its own reward and its own termination signal,
  i.e. it runs its own sub-episode inside the shared world.

Consequently, a replay batch built from this environment only differs from the
single agent case in the number of samples. Since the observation/action/reward
formats do not encode *which* agent a sample belongs to, every sample can be
handled independently by the learning algorithm.

The environment exposes the world through :meth:`step_multi`, which returns one
transition per controlled agent. ``step`` / ``reset`` (the regular single agent
gymnasium interface) give the ego agent's view of the same world, so the
environment can still be used as a drop in replacement of the ORCA env. Use
:class:`fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env.CrowdNavigationMultiAgentVecEnv`
to expose all controlled agents as ``n_envs = 1 + n_policy_crowd`` parallel
sample sources.

Args:
    n_crowd: total number of crowd members (ORCA driven + policy driven)
    n_policy_crowd: number of crowd members driven by the policy. If ``None``, it
        is derived from ``policy_percentage``. Must stay constant over the
        lifetime of the environment, since it defines the number of samples.
    policy_percentage: fraction of the crowd that is driven by the policy, only
        used when ``n_policy_crowd`` is ``None``
    resample_roles: resample *which* crowd members are policy driven at every
        reset (the *number* of policy driven members is always kept constant)
    agent_reset_mode: what happens to an agent that reached a terminal state
        (collision, reached its goal) or hit its time limit:

        * ``"immediate"``: the agent starts a new sub-episode right away and is
          repositioned. This is the usual vectorised environment behaviour and what
          a sampler needs to keep every sample source producing fresh samples.
        * ``"episode_end"`` (default): the agent stops acting and stays at its final
          position (frozen, still a static obstacle for everybody else) until *all*
          agents of the world finished their sub-episode, then the whole world
          restarts. Nothing is teleported in the middle of an episode. The frozen
          columns keep emitting constant, unrewarded samples; use
          ``CrowdNavigationMultiAgentVecEnv.flat_active_mask()`` or
          ``info['active']`` to filter them, and prefer ``"immediate"`` when
          collecting training samples.

    all other arguments are identical to
        :class:`~fancy_gym.envs.classic_control.crowd_navigation.crowd_navigation_orca.CrowdNavigationORCAEnv`
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import rvo2
from gymnasium.core import ObsType

from fancy_gym.envs.classic_control.crowd_navigation.crowd_navigation_orca import (
    CrowdNavigationORCAEnv
)


class CrowdNavigationORCAMultiEnv(CrowdNavigationORCAEnv):

    def __init__(
        self,
        n_crowd: int,
        dt: float = 0.1,
        width: int = 20,
        height: int = 20,
        interceptor_percentage: float = 0.5,
        discrete_action: bool = False,
        velocity_control: bool = False,
        lidar_rays: int = 0,
        sequence_obs: bool = False,
        const_vel: bool = False,
        one_way: bool = False,
        polar: bool = False,
        time_frame: int = 0,
        lidar_vel: bool = False,
        n_frames: int = 4,
        lidar_max: float = 0.0,
        intrinsic_rew: bool = False,
        avoid_agent_parameter: float = 2.,
        one_goal: bool = True,
        intersect_crowd: bool = False,
        obs_noise: bool = False,
        gca_spawn: bool = False,
        n_policy_crowd: Optional[int] = None,
        policy_percentage: float = 1.,
        resample_roles: bool = True,
        agent_reset_mode: str = "episode_end",
    ):
        # These need to be set before the parent constructor runs, as the parent
        # initialises the crowd and the ORCA simulation at the end of its __init__.
        assert agent_reset_mode in ("immediate", "episode_end"), \
            "agent_reset_mode must be 'immediate' or 'episode_end', " \
            f"got {agent_reset_mode!r}"
        self.agent_reset_mode = agent_reset_mode
        self._n_policy_crowd_arg = n_policy_crowd
        self.policy_percentage = policy_percentage
        self.resample_roles = resample_roles
        self.crowd_policy = None
        super().__init__(
            n_crowd,
            dt,
            width,
            height,
            interceptor_percentage,
            discrete_action=discrete_action,
            velocity_control=velocity_control,
            lidar_rays=lidar_rays,
            sequence_obs=sequence_obs,
            const_vel=const_vel,
            one_way=one_way,
            polar=polar,
            time_frame=time_frame,
            lidar_vel=lidar_vel,
            n_frames=n_frames,
            lidar_max=lidar_max,
            intrinsic_rew=intrinsic_rew,
            avoid_agent_parameter=avoid_agent_parameter,
            one_goal=one_goal,
            intersect_crowd=intersect_crowd,
            obs_noise=obs_noise,
            gca_spawn=gca_spawn,
        )
        self._reset_controlled_state()

    def set_num_crowd(self, n_crowd: int):
        super().set_num_crowd(n_crowd)
        self.SOCIAL_SPACE = self.SOCIAL_SPACE[:self.n_members]

    # ------------------------------------------------------------------ #
    # Roles: which crowd members are driven by the policy
    # ------------------------------------------------------------------ #
    def _resolve_n_policy_crowd(self, n_crowd: int) -> int:
        if self._n_policy_crowd_arg is not None:
            n_policy = int(self._n_policy_crowd_arg)
        else:
            n_policy = int(round(self.policy_percentage * n_crowd))
        return int(np.clip(n_policy, 0, n_crowd))

    def _ensure_roles(self, resample: bool = False):
        """Assign the controller (ORCA or policy) to every crowd member."""
        n_policy = self._resolve_n_policy_crowd(self.n_crowd)
        keep = (
            not resample and
            getattr(self, "_policy_crowd_ids", None) is not None and
            len(self._policy_crowd_ids) == n_policy and
            len(self._orca_crowd_ids) == self.n_crowd - n_policy
        )
        if keep:
            return

        roles = np.zeros(self.n_crowd, dtype=bool)
        if n_policy > 0:
            roles[np.random.choice(self.n_crowd, size=n_policy, replace=False)] = True
        self._crowd_is_policy = roles
        self._policy_crowd_ids = np.where(roles)[0]
        self._orca_crowd_ids = np.where(~roles)[0]
        self._n_policy_crowd = n_policy

        # controlled agent 0 is the ego agent, the others are policy crowd members
        self.n_controlled_agents = 1 + n_policy
        self._controlled_member_ids = np.concatenate(
            ([0], 1 + self._policy_crowd_ids)
        ).astype(int)

        # ORCA simulator layout: ego, policy crowd, ORCA crowd
        self._crowd_sim_idx = np.zeros(self.n_crowd, dtype=int)
        self._crowd_sim_idx[self._policy_crowd_ids] = 1 + np.arange(n_policy)
        self._crowd_sim_idx[self._orca_crowd_ids] = 1 + n_policy + np.arange(
            self.n_crowd - n_policy
        )

    @property
    def n_policy_crowd(self) -> int:
        """Number of crowd members driven by the policy (= number of extra samples)."""
        return self._n_policy_crowd

    @property
    def policy_crowd_ids(self) -> np.ndarray:
        """Indices (into ``_crowd_poss``) of the crowd members driven by the policy."""
        return self._policy_crowd_ids

    @property
    def orca_crowd_ids(self) -> np.ndarray:
        """Indices (into ``_crowd_poss``) of the crowd members driven by ORCA."""
        return self._orca_crowd_ids

    def crowd_controller(self, crowd_idx: int) -> str:
        """Return ``"policy"`` or ``"orca"`` for a given crowd member."""
        return "policy" if self._crowd_is_policy[crowd_idx] else "orca"

    # ------------------------------------------------------------------ #
    # Member state helpers: member 0 is the ego agent, 1..n the crowd
    # ------------------------------------------------------------------ #
    @property
    def n_members(self) -> int:
        return 1 + self.n_crowd

    def _member_poss(self) -> np.ndarray:
        return np.vstack([self._agent_pos[None, :], self._crowd_poss])

    def _member_vels(self) -> np.ndarray:
        return np.vstack([self._agent_vel[None, :], self._crowd_vels])

    def _member_goals(self) -> np.ndarray:
        return np.vstack([self._goal_pos[None, :], self._crowd_goal_poss])

    def _member_radii(self) -> np.ndarray:
        """Radius of every member. Policy driven members have the ego agent's body."""
        radii = np.concatenate(
            [[self.PHYSICAL_SPACE[0]], self.PHYSICAL_SPACE[1:1 + self.n_crowd]]
        )
        policy_ids = getattr(self, "_policy_crowd_ids", None)
        if policy_ids is not None and len(policy_ids) > 0:
            radii[1 + policy_ids] = self.PHYSICAL_SPACE[0]
        return radii

    def _set_member_state(self, member_idx: int, pos: np.ndarray, vel: np.ndarray):
        if member_idx == 0:
            self._agent_pos = np.asarray(pos, dtype=np.float64).copy()
            self._agent_vel = np.asarray(vel, dtype=np.float64).copy()
        else:
            crowd_idx = member_idx - 1
            self._crowd_poss[crowd_idx] = pos
            self._crowd_vels[crowd_idx] = vel

    def _controlled_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions, velocities and goals of the controlled agents."""
        poss = self._member_poss()
        vels = self._member_vels()
        goals = self._member_goals()
        ids = self._controlled_member_ids
        return poss[ids], vels[ids], goals[ids]

    # ------------------------------------------------------------------ #
    # Simulation handling
    # ------------------------------------------------------------------ #
    def _start_sim(self):
        self._ensure_roles(resample=self.resample_roles)
        max_neighbors = self.n_crowd
        params = (
            self.neighbor_dist, max_neighbors, self.time_horizon, self.time_horizon_obst
        )
        self.sim = rvo2.PyRVOSimulator(
            self._dt, *params, self.PHYSICAL_SPACE[0], self.CROWD_MAX_VEL
        )
        # agent 0: the ego agent
        self.sim.addAgent(
            tuple(self._agent_pos),
            *params,
            self.PHYSICAL_SPACE[0] / self.avoid_agent_parameter,
            self.AGENT_MAX_VEL,
            tuple(self._agent_vel)
        )
        # agents 1..n_policy: crowd members driven by the policy, they are the
        # trained agent, therefore they use the ego agent's parameters
        for crowd_idx in self._policy_crowd_ids:
            self.sim.addAgent(
                tuple(self._crowd_poss[crowd_idx]),
                *params,
                self.PHYSICAL_SPACE[0] / self.avoid_agent_parameter,
                self.AGENT_MAX_VEL,
                tuple(self._crowd_vels[crowd_idx])
            )
        # remaining agents: ORCA driven crowd members
        for crowd_idx in self._orca_crowd_ids:
            self.sim.addAgent(
                tuple(self._crowd_poss[crowd_idx]),
                *params,
                self.PHYSICAL_SPACE[crowd_idx + 1] + self.safety_space,
                self.CROWD_MAX_VEL,
                tuple(self._crowd_vels[crowd_idx])
            )

    def update_crowd(self):
        """Advance the ORCA driven crowd members by one time step.

        All members of the crowd are part of the ORCA simulation, so that the
        ORCA agents react to the policy driven agents in a reciprocal manner.
        Only the velocities of the ORCA driven members are taken from the
        simulation, the policy driven members are moved by their own actions in
        :meth:`step_multi`.
        """
        orca_ids = self._orca_crowd_ids
        orca_sim_ids = self._crowd_sim_idx[orca_ids]

        # push the current state of every simulated member into the simulator
        self.sim.setAgentPosition(0, tuple(self._agent_pos))
        self.sim.setAgentVelocity(0, tuple(self._agent_vel))
        self.sim.setAgentPrefVelocity(0, tuple(self._agent_vel))
        for crowd_idx in self._policy_crowd_ids:
            sim_idx = self._crowd_sim_idx[crowd_idx]
            self.sim.setAgentPosition(sim_idx, tuple(self._crowd_poss[crowd_idx]))
            self.sim.setAgentVelocity(sim_idx, tuple(self._crowd_vels[crowd_idx]))
            self.sim.setAgentPrefVelocity(
                sim_idx, tuple(self._crowd_vels[crowd_idx])
            )
        for crowd_idx in orca_ids:
            sim_idx = self._crowd_sim_idx[crowd_idx]
            self.sim.setAgentPosition(sim_idx, tuple(self._crowd_poss[crowd_idx]))
            self.sim.setAgentVelocity(sim_idx, tuple(self._crowd_vels[crowd_idx]))

        if len(orca_ids) == 0:
            self.sim.doStep()
            return

        orca_poss = self._crowd_poss[orca_ids]
        orca_vels = self._crowd_vels[orca_ids]
        orca_radii = self.PHYSICAL_SPACE[orca_ids + 1]

        crowd_pref_vels = self._crowd_goal_poss[orca_ids] - orca_poss
        crowd_pref_vels[np.linalg.norm(crowd_pref_vels, axis=-1) < orca_radii] = 0

        # update crowd goals
        if not self.one_goal and not self.run_test_case:
            crowd_goal_complete = np.logical_and(
                np.linalg.norm(crowd_pref_vels, axis=-1) < orca_radii,
                np.linalg.norm(orca_vels, axis=-1) < self.MAX_ACC * self._dt
            )
            if len(crowd_goal_complete) > 0 and np.any(crowd_goal_complete):
                self._crowd_goal_poss[orca_ids[crowd_goal_complete]] =\
                    self._gen_crowd_goal(orca_poss[crowd_goal_complete])
                crowd_pref_vels = self._crowd_goal_poss[orca_ids] - orca_poss

        diff_vel = crowd_pref_vels - orca_vels
        diff_speed = np.linalg.norm(diff_vel, axis=-1)
        over = diff_speed > self.MAX_ACC * self._dt
        if np.any(over):
            crowd_pref_vels[over] = orca_vels[over] + np.einsum(
                "ij,i->ij", diff_vel[over], 1 / diff_speed[over]
            ) * self.MAX_ACC * self._dt

        crowd_pref_vels_speed = np.linalg.norm(crowd_pref_vels, axis=-1)
        over_vel = crowd_pref_vels_speed > self.CROWD_MAX_VEL
        if np.any(over_vel):
            crowd_pref_vels[over_vel] = np.einsum(
                "ij,i->ij", crowd_pref_vels[over_vel],
                1 / crowd_pref_vels_speed[over_vel]
            ) * self.CROWD_MAX_VEL

        for sim_idx, pref_vel in zip(orca_sim_ids, crowd_pref_vels):
            self.sim.setAgentPrefVelocity(int(sim_idx), tuple(pref_vel))

        self.sim.doStep()

        for sim_idx, crowd_idx in zip(orca_sim_ids, orca_ids):
            self._crowd_vels[crowd_idx] = np.array(
                self.sim.getAgentVelocity(int(sim_idx))
            )
            self._crowd_poss[crowd_idx] += self._crowd_vels[crowd_idx] * self._dt

    # ------------------------------------------------------------------ #
    # Dynamics
    # ------------------------------------------------------------------ #
    def _integrate(
        self, pos: np.ndarray, vel: np.ndarray, action: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single agent dynamics, identical to ``BaseCrowdNavigationEnv.update_state``."""
        if self.discrete_action:
            if self.velocity_control:
                action = np.array([
                    self.CARTESIAN_VEL[action[0]], self.CARTESIAN_VEL[action[1]]
                ])
            else:
                action = np.array([
                    self.CARTESIAN_ACC[action[0]], self.CARTESIAN_ACC[action[1]]
                ])

        if self.velocity_control:
            vel_action = self.p2c(action) if self.polar and not self.non_polar_action\
                else np.asarray(action, dtype=np.float64)
            acc = (vel_action - vel) / self._dt
            acc_norm = np.linalg.norm(acc)
            if acc_norm > self.MAX_ACC:
                vel_action = vel + acc / acc_norm * self.MAX_ACC * self._dt
            vel_norm = np.linalg.norm(vel_action)
            if vel_norm > self.AGENT_MAX_VEL:
                vel_action = vel_action * (self.AGENT_MAX_VEL / vel_norm)
        else:
            acc = np.asarray(action, dtype=np.float64)
            acc_norm = np.linalg.norm(acc)
            if acc_norm > self.MAX_ACC:
                acc = acc * (self.MAX_ACC / acc_norm)
            vel_action = vel + acc * self._dt
            agent_speed = np.linalg.norm(vel_action)
            if agent_speed > self.AGENT_MAX_VEL:
                vel_action = vel_action * (self.AGENT_MAX_VEL / agent_speed)

        new_pos = pos + (vel + vel_action) * self._dt / 2
        new_pos = np.clip(
            new_pos,
            [-self.W_BORDER, -self.H_BORDER],
            [self.W_BORDER, self.H_BORDER]
        )
        return new_pos, vel_action

    # ------------------------------------------------------------------ #
    # Rewards and terminations, identical for every controlled agent
    # ------------------------------------------------------------------ #
    def _member_distances(self, poss: np.ndarray) -> np.ndarray:
        return np.linalg.norm(poss[:, None, :] - poss[None, :, :], axis=-1)

    def _check_goal_reached_multi(self) -> np.ndarray:
        poss, vels, goals = self._controlled_state()
        radii = self._member_radii()[self._controlled_member_ids]
        return np.logical_and(
            np.linalg.norm(goals - poss, axis=-1) < radii / 2,
            np.linalg.norm(vels, axis=-1) < self.MAX_ACC * self._dt
        )

    def _wall_collision_multi(self) -> np.ndarray:
        radii = self._member_radii()[self._controlled_member_ids]
        poss, _, _ = self._controlled_state()
        borders = np.array([self.W_BORDER, self.H_BORDER])
        return np.any(np.abs(poss) > borders - radii[:, None], axis=-1)

    def _collision_matrix(self) -> np.ndarray:
        """Boolean collision matrix ``(n_members, n_members)`` for the last step.

        Identical supersampling as ``BaseCrowdNavigationEnv._check_collisions``,
        but for every pair of members. The ego agent's row/column reproduces the
        single agent collision check.
        """
        poss = self._member_poss()
        radii = self._member_radii()
        if self.supersample_col:
            over_sample_by = self._dt / 0.01
            n_samples = int(over_sample_by) + 1
            fractions = (np.arange(0, n_samples) / over_sample_by)[:, None, None]
            samples = self._last_member_poss[None] + fractions * (
                poss - self._last_member_poss
            )[None]
        else:
            samples = poss[None]
        # (S, n_members, n_members)
        dists = np.linalg.norm(
            samples[:, :, None, :] - samples[:, None, :, :], axis=-1
        )
        thresholds = radii[:, None] + radii[None, :]
        return np.any(dists < thresholds[None], axis=0)

    def _check_collisions_multi(self) -> np.ndarray:
        collision_matrix = self._collision_matrix()
        wall_collision = self._wall_collision_multi()
        collided = np.zeros(self.n_controlled_agents, dtype=bool)
        for agent_idx, member_idx in enumerate(self._controlled_member_ids):
            others = np.arange(self.n_members) != member_idx
            collided[agent_idx] = bool(
                np.any(collision_matrix[member_idx, others])
            ) or bool(wall_collision[agent_idx])
        return collided

    def _compute_rewards(
        self, goal_reached: np.ndarray, is_collided: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """Reward for every controlled agent, same reward terms as the ego agent."""
        poss, vels, goals = self._controlled_state()
        last_poss = self._last_member_poss[self._controlled_member_ids]
        radii = self._member_radii()
        my_radii = radii[self._controlled_member_ids]

        # goal reward
        dg = np.linalg.norm(goals - poss, axis=-1)
        dg_old = np.linalg.norm(goals - last_poss, axis=-1)
        dg_diff = dg_old - dg
        goal_reward = self.Cg * np.sign(dg_diff) * dg_diff ** 2
        goal_reward[goal_reached] = self.Tc

        # crowd reward
        # pairwise distances between all members at the current state
        dists = self._member_distances(self._member_poss())
        crowd_reward = np.zeros(self.n_controlled_agents)
        for agent_idx, member_idx in enumerate(self._controlled_member_ids):
            if is_collided[agent_idx]:
                crowd_reward[agent_idx] = self.COLLISION_REWARD
                continue
            others = np.arange(self.n_members) != member_idx
            other_dists = np.maximum(dists[member_idx, others], 1e-8)
            in_range = other_dists < (
                self.SOCIAL_SPACE[others] + radii[member_idx]
            )
            crowd_reward[agent_idx] = np.sum(
                (1 - np.exp(self.Cc / other_dists)) * in_range
            )

        # wall reward
        wall_reward = np.zeros(self.n_controlled_agents)
        for agent_idx in range(self.n_controlled_agents):
            dist_walls = np.maximum(
                np.array([
                    self.W_BORDER - abs(poss[agent_idx][0]),
                    self.H_BORDER - abs(poss[agent_idx][1]),
                ]),
                my_radii[agent_idx]
            )
            wall_reward[agent_idx] = np.sum(
                (1 - np.exp(self.Cc / dist_walls)) *
                (dist_walls < my_radii[agent_idx] * 2)
            )

        rewards = goal_reward + crowd_reward + wall_reward
        infos = [
            dict(
                goal=goal_reward[i],
                collision=crowd_reward[i],
                wall=wall_reward[i],
                is_success=bool(goal_reached[i]),
            )
            for i in range(self.n_controlled_agents)
        ]
        return rewards, infos

    # ------------------------------------------------------------------ #
    # Observations
    # ------------------------------------------------------------------ #
    def _member_lidar(
        self, member_idx: int, agent_idx: int
    ) -> np.ndarray:
        """Lidar distances of one controlled agent to walls and all other members."""
        poss = self._member_poss()
        radii = self._member_radii()
        pos = poss[member_idx]
        wall_or_max_distances = np.min([
            (self.W_BORDER - np.where(self.RAY_COS > 0, pos[0], -pos[0])) /
            np.abs(self.RAY_COS),
            (self.H_BORDER - np.where(self.RAY_SIN > 0, pos[1], -pos[1])) /
            np.abs(self.RAY_SIN)
        ], axis=0)
        if self.lidar_max is not None:
            wall_or_max_distances = np.minimum(
                wall_or_max_distances,
                np.ones_like(wall_or_max_distances) * self.lidar_max
            )

        others = np.arange(self.n_members) != member_idx
        if np.any(others):
            other_poss = poss[others] - pos
            x_rel, y_rel = other_poss[:, 0], other_poss[:, 1]
            orthog_dist = np.abs(
                np.outer(x_rel, self.RAY_SIN) - np.outer(y_rel, self.RAY_COS)
            )
            other_radii = np.repeat(radii[others], orthog_dist.shape[-1]).reshape(
                orthog_dist.shape
            )
            intersections_mask = orthog_dist <= other_radii
            along_dist = np.outer(x_rel, self.RAY_COS) + np.outer(y_rel, self.RAY_SIN)
            orthog_to_intersect_dist = np.sqrt(np.maximum(
                other_radii ** 2 - orthog_dist ** 2, 0
            ))
            intersect_distances = np.where(
                intersections_mask, along_dist - orthog_to_intersect_dist, np.inf
            )
            intersect_distances = np.where(
                intersect_distances < self.lidar_max, intersect_distances, np.inf
            )
            min_intersect_distances = np.min(
                np.where(intersect_distances > 0, intersect_distances, np.inf), axis=0
            )
            ray_distances = np.minimum(min_intersect_distances, wall_or_max_distances)
        else:
            intersections_mask = np.zeros((0, self.N_RAYS), dtype=bool)
            intersect_distances = np.zeros((0, self.N_RAYS))
            min_intersect_distances = np.full(self.N_RAYS, np.inf)
            ray_distances = wall_or_max_distances

        self._lidar_cache[agent_idx] = (
            intersections_mask, intersect_distances, min_intersect_distances
        )
        return ray_distances

    def _lidar_obs(self, member_idx: int, agent_idx: int) -> np.ndarray:
        ray_distances = self._member_lidar(member_idx, agent_idx)
        if agent_idx == 0:
            # keep the single agent attribute in sync for the inherited renderer
            self.ray_distances = ray_distances
        frames = self._last_frames[agent_idx]
        if not self.use_time_frame and not self.lidar_vel:
            if not np.any(frames):
                frames[:] = ray_distances
            else:
                frames[:-1] = frames[1:]
                frames[-1] = ray_distances
        elif self.lidar_vel:
            intersections_mask, intersect_distances, min_intersect_distances =\
                self._lidar_cache[agent_idx]
            ray_velocities = np.zeros(ray_distances.shape)
            poss = self._member_poss()
            vels = self._member_vels()
            if intersections_mask.shape[0] > 0:
                others = np.arange(self.n_members) != member_idx
                others_vels = vels[others]
                vel_along_all_dir_all = np.einsum(
                    "ij,ij->i",
                    np.concatenate(
                        [np.array(list(zip(self.RAY_COS, self.RAY_SIN)))] *
                        intersections_mask.shape[0]
                    ),
                    np.repeat(others_vels, self.N_RAYS, axis=0)
                )
                vel_along_all_dir_all *= intersections_mask.flatten()
                viable_distances = np.where(
                    intersect_distances > 0, intersect_distances, np.inf
                )
                closest_idx = np.argmin(viable_distances, axis=0)
                vel_along_dir = vel_along_all_dir_all[
                    closest_idx * self.N_RAYS + np.arange(self.N_RAYS)
                ]
                intersection_mask_dir = min_intersect_distances != np.inf
                ray_velocities = vel_along_dir * intersection_mask_dir
            frames[0] = ray_distances
            frames[1] = ray_velocities
        else:
            second_frames = self._last_second_frames[agent_idx]
            if not np.any(second_frames):
                second_frames[:] = ray_distances
            else:
                second_frames[:-1] = second_frames[1:]
                second_frames[-1] = ray_distances
            frame_times = np.arange(self.frame_steps)
            target_times = np.linspace(0, self.frame_steps - 1, self._n_frames)
            for ray in range(self.N_RAYS):
                frames[:, ray] = np.interp(
                    target_times, frame_times, second_frames[:, ray]
                )
        return frames.flatten()

    def _obs_for_controlled(self, agent_idx: int) -> np.ndarray:
        """Observation of one controlled agent in the ego agent's observation format."""
        member_idx = self._controlled_member_ids[agent_idx]
        poss = self._member_poss()
        vels = self._member_vels()
        goals = self._member_goals()

        others = np.arange(self.n_members) != member_idx
        rel_goal_pos = goals[member_idx] - poss[member_idx]
        rel_others_pos = poss[others] - poss[member_idx]
        own_vel = vels[member_idx].copy()
        others_vels = vels[others]

        if self.lidar:
            rel_goal_pos = self.c2p(rel_goal_pos) if self.polar else rel_goal_pos
            own_vel = self.c2p(own_vel) if self.polar else own_vel
            lidar = self._lidar_obs(member_idx, agent_idx)
            if self.obs_noise:
                rel_goal_pos = rel_goal_pos + np.random.normal(
                    0, 0.02, size=len(rel_goal_pos)
                )
                own_vel = own_vel + np.random.normal(0, 0.02, size=len(own_vel))
                frames = self._last_frames[agent_idx]
                frames[0] = frames[0] + np.random.normal(0, 0.04, size=len(frames[0]))
                frames[1] = frames[1] + np.random.normal(0, 0.04, size=len(frames[1]))
                frames[0] = frames[0] * (np.random.random(size=len(frames[0])) > 0.05)
                frames[1] = frames[1] * (np.random.random(size=len(frames[1])) > 0.05)
                lidar = frames.flatten()
            return np.concatenate([rel_goal_pos, own_vel, lidar])

        if self.seq_obs:
            if not self.polar:
                raise NotImplementedError(
                    "sequence observations are only defined for polar observations"
                )
            orient = own_vel / np.linalg.norm(own_vel)\
                if np.linalg.norm(own_vel) > 0 else np.array([1, 0])
            goal_angle_rel_orient = np.sign(np.cross(rel_goal_pos, orient)) *\
                np.arccos(np.clip(
                    np.dot(rel_goal_pos / np.linalg.norm(rel_goal_pos), orient),
                    -1.0, 1.0
                ))
            others_angle_rel_orient = np.sign(np.cross(rel_others_pos, orient)) *\
                np.arccos(np.clip(
                    np.dot(
                        np.einsum(
                            "ij,i->ij", rel_others_pos,
                            1 / np.linalg.norm(rel_others_pos, axis=-1)
                        ),
                        orient,
                    ),
                    -1.0, 1.0
                ))
            others_vel_rel_norm = np.dot(others_vels, orient)
            if self.var_radius:
                return np.concatenate([
                    np.concatenate([
                        self.c2p(poss[member_idx]), [np.linalg.norm(own_vel)],
                        [self.PHYSICAL_SPACE[0]]
                    ]),
                    np.concatenate([
                        [np.linalg.norm(rel_goal_pos), goal_angle_rel_orient], [0, 0],
                    ]),
                    np.concatenate([
                        np.linalg.norm(rel_others_pos, axis=-1).reshape(-1, 1),
                        others_angle_rel_orient.reshape(-1, 1),
                        others_vel_rel_norm.reshape(-1, 1),
                        self._member_radii()[others].reshape(-1, 1)
                    ], axis=-1).flatten(),
                ])
            return np.concatenate([
                np.concatenate([
                    self.c2p(poss[member_idx]), [np.linalg.norm(own_vel)]
                ]),
                np.concatenate([
                    [np.linalg.norm(rel_goal_pos), goal_angle_rel_orient], [0]
                ]),
                np.concatenate([
                    np.linalg.norm(rel_others_pos, axis=-1).reshape(-1, 1),
                    others_angle_rel_orient.reshape(-1, 1),
                    others_vel_rel_norm.reshape(-1, 1)
                ], axis=-1).flatten(),
            ])

        rel_goal_pos = self.c2p(rel_goal_pos) if self.polar else rel_goal_pos
        rel_others_pos = self.c2p(rel_others_pos) if self.polar else rel_others_pos
        own_vel = self.c2p(own_vel) if self.polar else own_vel
        dist_walls = np.array([
            [self.W_BORDER - poss[member_idx][0],
             self.W_BORDER + poss[member_idx][0]],
            [self.H_BORDER - poss[member_idx][1],
             self.H_BORDER + poss[member_idx][1]]
        ])
        obs = np.concatenate([
            rel_goal_pos,
            rel_others_pos.flatten(),
            own_vel,
            others_vels.flatten(),
            dist_walls.flatten(),
        ])
        if self.var_radius:
            obs = np.concatenate([obs, self._member_radii()])
        return obs

    def _obs_multi(self) -> np.ndarray:
        """Observations of all controlled agents, shape ``(n_agents, obs_dim)``."""
        return np.stack([
            self._obs_for_controlled(i) for i in range(self.n_controlled_agents)
        ]).astype(np.float32)

    def _get_obs(self) -> ObsType:
        """Observation of the ego agent, i.e. the regular single agent observation."""
        return self._obs_for_controlled(0).astype(np.float32)

    def _get_reward(self, action: Optional[np.ndarray] = None):
        rewards, infos = self._compute_rewards(
            self._check_goal_reached_multi(), self._check_collisions_multi()
        )
        return rewards[0], infos[0]

    # ------------------------------------------------------------------ #
    # Environment interaction
    # ------------------------------------------------------------------ #
    def _reset_controlled_state(self):
        self._last_actions = np.zeros(
            (self.n_controlled_agents,) + tuple(self.action_space.shape)
        )
        self._controlled_steps = np.zeros(self.n_controlled_agents, dtype=int)
        self._active = np.ones(self.n_controlled_agents, dtype=bool)
        self._last_member_poss = self._member_poss().copy()
        self._last_obs = None
        self._lidar_cache = [None] * self.n_controlled_agents
        if self.lidar:
            self._last_frames = np.zeros(
                (self.n_controlled_agents, self._n_frames, self.N_RAYS)
            )
            if self.use_time_frame:
                self._last_second_frames = np.zeros(
                    (self.n_controlled_agents, self.frame_steps, self.N_RAYS)
                )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[ObsType, Dict[str, Any]]:
        _, info = super().reset(seed=seed, options=options)
        self._reset_controlled_state()
        info = dict(info)
        info['n_controlled_agents'] = self.n_controlled_agents
        info['policy_crowd_ids'] = self._policy_crowd_ids.copy()
        observations = self._obs_multi()
        self._last_obs = observations
        return observations[0], info

    def step_multi(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Advance the world by one time step.

        Args:
            actions: ``(n_controlled_agents, action_dim)`` actions, row 0 belongs to
                the ego agent, the others to the policy driven crowd members in the
                order of :attr:`policy_crowd_ids`.

        Returns:
            ``(observations, rewards, terminated, truncated, infos)`` with one entry
            per controlled agent. Nothing is reset here, resetting the sub-episodes
            is the responsibility of the caller (see
            ``CrowdNavigationMultiAgentVecEnv``).
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim == 1:
            actions = actions[None]
        actions = actions.reshape(self.n_controlled_agents, -1)

        self._last_member_poss = self._member_poss().copy()
        self._last_agent_pos = self._agent_pos.copy()
        self._last_crowd_poss = self._crowd_poss.copy()

        # 1) apply the actions of every *active* controlled agent. Agents that
        #    already finished their sub-episode stay where they are and do not act.
        poss = self._member_poss()
        vels = self._member_vels()
        for agent_idx, member_idx in enumerate(self._controlled_member_ids):
            if not self._active[agent_idx]:
                continue
            new_pos, new_vel = self._integrate(
                poss[member_idx], vels[member_idx], actions[agent_idx]
            )
            self._set_member_state(member_idx, new_pos, new_vel)

        # 2) advance the ORCA driven crowd members
        self.update_crowd()

        # 3) terminations and rewards of every controlled agent
        goal_reached = self._check_goal_reached_multi()
        is_collided = self._check_collisions_multi()
        rewards, infos = self._compute_rewards(goal_reached, is_collided)

        self._goal_reached = bool(goal_reached[0])
        self._is_collided = bool(is_collided[0])
        self._current_reward = rewards[0]
        self._steps += 1
        self._controlled_steps += 1
        self._last_actions = actions

        # an agent that already finished its sub-episode can not terminate again
        terminated = np.logical_and(
            np.logical_or(goal_reached, is_collided), self._active
        )
        truncated = np.zeros(self.n_controlled_agents, dtype=bool)

        # inactive agents are parked in the world, they neither act nor are rewarded
        for agent_idx in range(self.n_controlled_agents):
            infos[agent_idx]['active'] = bool(self._active[agent_idx])
            if not self._active[agent_idx]:
                rewards[agent_idx] = 0.
                infos[agent_idx].update(goal=0., collision=0., wall=0., is_success=False)

        observations = self._obs_multi()
        self._last_obs = observations
        return observations, rewards, terminated, truncated, infos

    def set_crowd_policy(self, policy: Optional[Callable[[np.ndarray], np.ndarray]]):
        """Attach a policy used to drive the crowd in the single agent interface.

        The callable receives the ``(n_policy_crowd, obs_dim)`` observations of the
        policy driven crowd members and has to return ``(n_policy_crowd, action_dim)``
        actions. It is only used by :meth:`step`, the multi agent interface
        (:meth:`step_multi`) always receives the actions from the caller.
        """
        self.crowd_policy = policy

    def _default_actions(self) -> np.ndarray:
        actions = self._last_actions.copy()
        if self._n_policy_crowd > 0 and self.crowd_policy is not None:
            crowd_obs = self._last_obs[1:] if self._last_obs is not None\
                else self._obs_multi()[1:]
            crowd_actions = np.asarray(self.crowd_policy(crowd_obs), dtype=np.float64)
            actions[1:] = crowd_actions.reshape(self._n_policy_crowd, -1)
        return actions

    def step(self, action: np.ndarray):
        """Ego agent (single agent) view of the world, for gymnasium compatibility."""
        actions = self._default_actions()
        actions[0] = np.asarray(action, dtype=np.float64).reshape(-1)
        observations, rewards, terminated, truncated, infos = self.step_multi(actions)

        info = dict(infos[0])
        if self.intrinsic_rew:
            rew, new_info = self._get_intrinsic_reward()
            rewards[0] += rew
            info.update(new_info)
        info['n_controlled_agents'] = self.n_controlled_agents
        return observations[0], rewards[0], bool(terminated[0]), False, info

    # ------------------------------------------------------------------ #
    # Independent sub-episodes
    # ------------------------------------------------------------------ #
    def _spawn_member(
        self, member_idx: int, tries: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Spawn position and goal for a single member, avoiding the other members."""
        radii = self._member_radii()
        radius = radii[member_idx]
        agent_radius = self.PHYSICAL_SPACE[0]
        poss = self._member_poss()
        goals = self._member_goals()
        others = np.arange(self.n_members) != member_idx
        other_poss = poss[others]
        other_goals = goals[others]
        other_radii = radii[others]
        has_others = len(other_poss) > 0

        for _ in range(tries):
            pos = np.random.uniform(
                [-self.W_BORDER + radius * 1.2, -self.H_BORDER + radius * 1.2],
                [self.W_BORDER - radius * 1.2, self.H_BORDER - radius * 1.2]
            )
            if has_others and np.min(
                np.linalg.norm(other_poss - pos, axis=-1)
            ) < self.MIN_SPAWN_DIST:
                continue
            goal = np.random.uniform(
                [-self.W_BORDER + agent_radius, -self.H_BORDER + agent_radius],
                [self.W_BORDER - agent_radius, self.H_BORDER - agent_radius]
            )
            if np.linalg.norm(goal - pos) < 2 * max(self.PERSONAL_SPACE[0], radius):
                continue
            if has_others and (
                np.any(
                    np.linalg.norm(other_poss - goal, axis=-1) <
                    self.SOCIAL_SPACE[0] + other_radii
                ) or np.any(
                    np.linalg.norm(other_goals - goal, axis=-1) <
                    self.SOCIAL_SPACE[0] + other_radii
                )
            ):
                continue
            return pos, goal

        # fall back to a random, but valid spawn inside the environment bounds
        pos = np.random.uniform(
            [-self.W_BORDER + radius * 1.2, -self.H_BORDER + radius * 1.2],
            [self.W_BORDER - radius * 1.2, self.H_BORDER - radius * 1.2]
        )
        goal = np.random.uniform(
            [-self.W_BORDER + agent_radius, -self.H_BORDER + agent_radius],
            [self.W_BORDER - agent_radius, self.H_BORDER - agent_radius]
        )
        return pos, goal

    def respawn_agent(self, agent_idx: int) -> np.ndarray:
        """Start a new sub-episode for one controlled agent.

        Only the state of the selected agent is reset, the world and all other
        agents continue.

        Args:
            agent_idx: index of the controlled agent (0 is the ego agent)

        Returns:
            The first observation of the new sub-episode.
        """
        member_idx = self._controlled_member_ids[agent_idx]
        pos, goal = self._spawn_member(member_idx)

        if member_idx == 0:
            self._agent_pos = pos
            self._agent_vel = np.zeros(2)
            self._goal_pos = goal
            self._last_agent_pos = pos.copy()
            self.exec_traj = [pos.copy()]
        else:
            crowd_idx = member_idx - 1
            self._crowd_poss[crowd_idx] = pos
            self._crowd_vels[crowd_idx] = np.zeros(2)
            self._crowd_goal_poss[crowd_idx] = goal
            if self.lidar:
                self._last_frames[agent_idx] *= 0
                if self.use_time_frame:
                    self._last_second_frames[agent_idx] *= 0

        self._last_member_poss[member_idx] = pos
        self._last_actions[agent_idx] = np.zeros_like(self._last_actions[agent_idx])
        self._controlled_steps[agent_idx] = 0
        self._active[agent_idx] = True
        observation = self._obs_for_controlled(agent_idx).astype(np.float32)
        if self._last_obs is not None:
            self._last_obs[agent_idx] = observation
        return observation

    def is_active(self, agent_idx: int) -> bool:
        """Whether a controlled agent is still running its current sub-episode."""
        return bool(self._active[agent_idx])

    @property
    def n_active(self) -> int:
        """Number of controlled agents that did not finish their sub-episode yet."""
        return int(np.sum(self._active))

    def freeze_agent(self, agent_idx: int) -> np.ndarray:
        """Stop a controlled agent in place instead of respawning it.

        The agent keeps its position (it stays a static obstacle for everybody else)
        and its velocity is set to zero. It neither acts nor receives a reward until
        :meth:`respawn_agent` is called for it - used by
        ``CrowdNavigationMultiAgentVecEnv`` with ``agent_reset_mode='episode_end'``.

        Args:
            agent_idx: index of the controlled agent (0 is the ego agent)

        Returns:
            The (unchanged) observation of that agent.
        """
        member_idx = self._controlled_member_ids[agent_idx]
        self._set_member_state(
            member_idx, self._member_poss()[member_idx], np.zeros(2)
        )
        self._last_member_poss[member_idx] = self._member_poss()[member_idx]
        self._active[agent_idx] = False
        observation = self._obs_for_controlled(agent_idx).astype(np.float32)
        if self._last_obs is not None:
            self._last_obs[agent_idx] = observation
        return observation

    def step_count(self, agent_idx: int) -> int:
        """Number of steps the current sub-episode of a controlled agent has run."""
        return int(self._controlled_steps[agent_idx])

    def respawn_all(self) -> np.ndarray:
        """Start new sub-episodes for all controlled agents at once.

        Returns:
            The observations of all controlled agents after the reset.
        """
        for agent_idx in range(self.n_controlled_agents):
            self.respawn_agent(agent_idx)
        return self._obs_multi()

