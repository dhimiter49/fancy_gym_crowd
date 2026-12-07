"""
Multi-Agent Crowd Navigation Environment

This environment extends the single-agent crowd navigation to support multiple agents
controlled simultaneously. All agents navigate toward their goals while avoiding
collisions with each other, the crowd, and walls.
"""

from typing import Tuple, Optional, Any, Dict, List, Union
import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate as interp
from gymnasium import spaces
from gymnasium.core import ObsType

from fancy_gym.envs.classic_control.crowd_navigation.base_crowd_navigation import BaseCrowdNavigationEnv
from fancy_gym.envs.classic_control.crowd_navigation.utils import REPLAN_MOVING


class MultiAgentCrowdNavigationEnv(BaseCrowdNavigationEnv):
    """
    Multi-Agent Crowd Navigation Environment.

    Multiple agents navigate in the same space with a crowd of moving obstacles.
    Each agent has its own goal and must avoid collisions with other agents,
    crowd members, and walls.

    Args:
        n_agents: Number of agents in the environment
        n_crowd: Number of crowd members
        dt: Time step size
        width: Width of the environment
        height: Height of the environment
        interceptor_percentage: Percentage of crowd members that are interceptors
        discrete_action: Whether to use discrete actions
        velocity_control: Whether to use velocity control
        lidar_rays: Number of LiDAR rays, if 0 no LiDAR is used
        lidar_max: Maximum distance for LiDAR rays
        sequence_obs: Whether to use sequence observations
        const_vel: Whether crowd members move with constant velocity
        one_way: Whether crowd members move in one direction
        polar: Whether to use polar coordinates for observations
        time_frame: Time frame for stacking observations
        lidar_vel: Whether to include velocity in LiDAR observations
        n_frames: Number of frames to stack for LiDAR
        intrinsic_rew: Whether to use intrinsic rewards
        one_goal: Whether all agents share the same goal
        obs_noise: Whether to add observation noise
    """
    def __init__(
        self,
        n_agents: int = 2,
        n_crowd: int = 5,
        dt: float = 0.1,
        width: int = 20,
        height: int = 20,
        interceptor_percentage: float = 0.5,
        discrete_action: bool = False,
        velocity_control: bool = False,
        lidar_rays: int = 0,
        lidar_max: float = 0.0,
        sequence_obs: bool = False,
        const_vel: bool = False,
        one_way: bool = False,
        polar: bool = False,
        time_frame: int = 0,
        lidar_vel: bool = False,
        n_frames: int = 4,
        intrinsic_rew: bool = False,
        one_goal: bool = False,
        obs_noise: bool = False
    ):
        assert n_agents > 1, "Number of agents must be greater than 1 for multi-agent environment"

        self.n_agents = n_agents
        self.one_goal = one_goal
        self.MAX_EPISODE_STEPS = 100 if not one_way else 250
        self.const_vel = const_vel
        self.one_way = one_way
        self.polar = polar
        self.replan = REPLAN_MOVING

        # Initialize base environment with one agent (we'll override this)
        super(BaseCrowdNavigationEnv, self).__init__(
            n_crowd=n_crowd,
            width=width,
            height=height,
            interceptor_percentage=interceptor_percentage,
            allow_collision=False,
            discrete_action=discrete_action,
            velocity_control=velocity_control,
            dt=dt,
        )

        self._old_actions = [None] * self.n_agents
        self.seq_obs = sequence_obs
        self.intrinsic_rew = intrinsic_rew
        self.lidar = lidar_rays != 0
        self.lidar_max = lidar_max if lidar_max > 0.0 else np.inf
        self.obs_noise = obs_noise

        # Initialize agent-specific variables
        self._agent_poss = None
        self._agent_vels = None
        self._goal_poss = None
        self._last_agent_poss = None
        self._goal_reached = [False] * self.n_agents
        self._is_collided = [False] * self.n_agents
        self.exec_trajs = [[] for _ in range(self.n_agents)]
        self.exec_actions = [[] for _ in range(self.n_agents)]

        max_dist = np.linalg.norm(np.array([self.WIDTH, self.HEIGHT]))

        # LiDAR setup for each agent
        if self.lidar:
            self.lidar_vel = lidar_vel
            self.N_RAYS = lidar_rays
            self._n_frames = n_frames if not self.lidar_vel else 2  # one for each pos-vel
            self.use_time_frame = time_frame != 0
            self.time_frame = time_frame
            if self.use_time_frame:
                self.frame_steps = int((time_frame * 10) / (self.dt * 10))

            # Shared LiDAR configuration
            self.RAY_ANGLES = np.linspace(
                0, 2 * np.pi, self.N_RAYS, endpoint=False
            ) + 1e-6
            self.RAY_COS = np.cos(self.RAY_ANGLES)
            self.RAY_SIN = np.sin(self.RAY_ANGLES)

            # Initialize last frames for each agent
            self._last_frames = [
                np.zeros((self._n_frames, self.N_RAYS)) for _ in range(self.n_agents)
            ]
            if self.use_time_frame:
                self._last_second_frames = [
                    np.zeros((self.frame_steps, self.N_RAYS)) for _ in range(self.n_agents)
                ]

        # Define observation space for each agent
        if self.lidar:
            if self.lidar_vel:
                if self.polar:
                    state_bound_min = np.hstack([
                        [0, -np.pi],  # Relative goal position (polar)
                        [0, -np.pi],  # Agent velocity (polar)
                        [0] * self.N_RAYS * 2,  # LiDAR distances and velocities
                    ])
                    state_bound_max = np.hstack([
                        [max_dist, np.pi],  # Relative goal position (polar)
                        [self.AGENT_MAX_VEL, np.pi],  # Agent velocity (polar)
                        [max_dist] * self.N_RAYS,  # LiDAR distances
                        [self.CROWD_MAX_VEL] * self.N_RAYS,  # LiDAR velocities
                    ])
                else:
                    state_bound_min = np.hstack([
                        [-self.WIDTH, -self.HEIGHT],  # Relative goal position
                        [-self.AGENT_MAX_VEL, -self.AGENT_MAX_VEL],  # Agent velocity
                        [0] * self.N_RAYS * 2,  # LiDAR distances and velocities
                    ])
                    state_bound_max = np.hstack([
                        [self.WIDTH, self.HEIGHT],  # Relative goal position
                        [self.AGENT_MAX_VEL, self.AGENT_MAX_VEL],  # Agent velocity
                        [max_dist] * self.N_RAYS,  # LiDAR distances
                        [self.CROWD_MAX_VEL] * self.N_RAYS,  # LiDAR velocities
                    ])
            else:
                if self.polar:
                    state_bound_min = np.hstack([
                        [0, -np.pi],  # Relative goal position (polar)
                        [0, -np.pi],  # Agent velocity (polar)
                        [0] * self.N_RAYS * self._n_frames,  # LiDAR distances
                    ])
                    state_bound_max = np.hstack([
                        [max_dist, np.pi],  # Relative goal position (polar)
                        [self.AGENT_MAX_VEL, np.pi],  # Agent velocity (polar)
                        [max_dist] * self.N_RAYS * self._n_frames,  # LiDAR distances
                    ])
                else:
                    state_bound_min = np.hstack([
                        [-self.WIDTH, -self.HEIGHT],  # Relative goal position
                        [-self.AGENT_MAX_VEL, -self.AGENT_MAX_VEL],  # Agent velocity
                        [0] * self.N_RAYS * self._n_frames,  # LiDAR distances
                    ])
                    state_bound_max = np.hstack([
                        [self.WIDTH, self.HEIGHT],  # Relative goal position
                        [self.AGENT_MAX_VEL, self.AGENT_MAX_VEL],  # Agent velocity
                        [max_dist] * self.N_RAYS * self._n_frames,  # LiDAR distances
                    ])
        else:
            # Non-LiDAR observation space
            if self.polar:
                state_bound_min = np.hstack([
                    [0, -np.pi],  # Relative goal position (polar)
                    [0, -np.pi],  # Agent velocity (polar)
                    [0] * (2 + self.n_crowd * 2),  # Crowd positions and velocities
                ])
                state_bound_max = np.hstack([
                    [max_dist, np.pi],  # Relative goal position (polar)
                    [self.AGENT_MAX_VEL, np.pi],  # Agent velocity (polar)
                    [max_dist] * (1 + self.n_crowd) + [self.CROWD_MAX_VEL] * self.n_crowd,  # Crowd
                ])
            else:
                state_bound_min = np.hstack([
                    [-self.WIDTH, -self.HEIGHT],  # Relative goal position
                    [-self.AGENT_MAX_VEL, -self.AGENT_MAX_VEL],  # Agent velocity
                    [-self.WIDTH, -self.HEIGHT] * (1 + self.n_crowd),  # Crowd positions
                    [-self.CROWD_MAX_VEL, -self.CROWD_MAX_VEL] * self.n_crowd,  # Crowd velocities
                ])
                state_bound_max = np.hstack([
                    [self.WIDTH, self.HEIGHT],  # Relative goal position
                    [self.AGENT_MAX_VEL, self.AGENT_MAX_VEL],  # Agent velocity
                    [self.WIDTH, self.HEIGHT] * (1 + self.n_crowd),  # Crowd positions
                    [self.CROWD_MAX_VEL, self.CROWD_MAX_VEL] * self.n_crowd,  # Crowd velocities
                ])

        # Create observation space for each agent
        self.observation_space = spaces.Dict({
            f'agent_{i}': spaces.Box(
                low=state_bound_min,
                high=state_bound_max,
                shape=state_bound_min.shape
            ) for i in range(self.n_agents)
        })

        # Create action space for each agent (same as single-agent)
        if self.discrete_action:
            self.action_space = spaces.Dict({
                f'agent_{i}': spaces.Discrete(5) for i in range(self.n_agents)
            })
        else:
            if self.velocity_control:
                action_bound_min = np.array([-self.AGENT_MAX_VEL, -self.AGENT_MAX_VEL])
                action_bound_max = np.array([self.AGENT_MAX_VEL, self.AGENT_MAX_VEL])
            else:
                action_bound_min = np.array([-self.AGENT_MAX_ACC, -self.AGENT_MAX_ACC])
                action_bound_max = np.array([self.AGENT_MAX_ACC, self.AGENT_MAX_ACC])

            self.action_space = spaces.Dict({
                f'agent_{i}': spaces.Box(
                    low=action_bound_min,
                    high=action_bound_max,
                    shape=action_bound_min.shape
                ) for i in range(self.n_agents)
            })

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, ObsType], Dict[str, Any]]:
        """Reset the environment and return initial observations for all agents."""
        # Reset LiDAR frames if using LiDAR
        if self.lidar:
            self._last_frames = [
                np.zeros((self._n_frames, self.N_RAYS)) for _ in range(self.n_agents)
            ]
            if self.use_time_frame:
                self._last_second_frames = [
                    np.zeros((self.frame_steps, self.N_RAYS)) for _ in range(self.n_agents)
                ]

        self._old_actions = [None] * self.n_agents
        self._goal_reached = [False] * self.n_agents
        self._is_collided = [False] * self.n_agents
        self.exec_trajs = [[] for _ in range(self.n_agents)]
        self.exec_actions = [[] for _ in range(self.n_agents)]
        self.traj_idx = 0

        # Initialize environment variables
        self._agent_poss, self._agent_vels, self._goal_poss, self._crowd_poss, self._crowd_vels = self._start_env_vars_multi()
        self._last_agent_poss = self._agent_poss.copy()

        # Return observations for all agents
        observations = {}
        for i in range(self.n_agents):
            observations[f'agent_{i}'] = self._get_obs(i)

        info = {
            'agent_positions': self._agent_poss,
            'agent_velocities': self._agent_vels,
            'goal_positions': self._goal_poss,
            'crowd_positions': self._crowd_poss,
            'crowd_velocities': self._crowd_vels
        }

        return observations, info

    def _start_env_vars_multi(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Initialize environment variables for multi-agent setup.

        Returns:
            Tuple containing:
            - agent_positions: Array of shape (n_agents, 2)
            - agent_velocities: Array of shape (n_agents, 2)
            - goal_positions: Array of shape (n_agents, 2)
            - crowd_positions: Array of shape (n_crowd, 2)
            - crowd_velocities: Array of shape (n_crowd, 2)
        """
        # Initialize crowd (same as single-agent)
        crowd_poss = np.random.uniform(
            [-self.W_BORDER, -self.H_BORDER],
            [self.W_BORDER, self.H_BORDER],
            (self.n_crowd, 2)
        )

        # Make sure crowd is not too close to each other
        for i in range(self.n_crowd):
            for j in range(i):
                while np.linalg.norm(crowd_poss[i] - crowd_poss[j]) < self.SOCIAL_SPACE[1] * 2:
                    crowd_poss[i] = np.random.uniform(
                        [-self.W_BORDER, -self.H_BORDER],
                        [self.W_BORDER, self.H_BORDER],
                        (2,)
                    )

        # Initialize crowd velocities
        next_crowd_vels = np.zeros((self.n_crowd, 2))

        if self.const_vel:
            if self.one_way:
                idxs = np.random.choice([-1, 1], self.n_crowd)
                dirs = np.random.uniform(
                    [-self.W_BORDER, -self.H_BORDER],
                    [self.W_BORDER, self.H_BORDER],
                    (self.n_crowd, 2)
                ) - crowd_poss
                pol_vels = self.c2p(dirs)
                pol_vels[:, 0] = np.random.uniform(0.5, self.CROWD_MAX_VEL, self.n_crowd)
                pol_vels[:, 1] += np.random.uniform(0, np.pi * 1 / 6, self.n_crowd) * idxs
            else:
                to_right_idxs = crowd_poss[:, 0] >= 0
                to_left_idxs = crowd_poss[:, 0] < 0
                pol_vels = np.zeros([self.n_crowd, 2])
                pol_vels[to_right_idxs] = np.random.uniform(
                    [0.5, np.pi * 5 / 6], [self.CROWD_MAX_VEL, np.pi * 7 / 6],
                    (int(np.sum(to_right_idxs)), 2)
                )
                pol_vels[to_left_idxs] = np.random.uniform(
                    [0.5, -np.pi * 1 / 6], [self.CROWD_MAX_VEL, np.pi * 1 / 6],
                    (int(np.sum(to_left_idxs)), 2)
                )
            over_pi_idxs = pol_vels[:, 1] > np.pi
            pol_vels[over_pi_idxs, 1] += -2 * np.pi
            under_pi_idxs = pol_vels[:, 1] < -np.pi
            pol_vels[under_pi_idxs, 1] += 2 * np.pi
            next_crowd_vels = self.p2c(pol_vels)
        else:
            self._crowd_goal_poss, self._planned_crowd_vels, next_crowd_vels = self._gen_crowd_goal_and_plan(crowd_poss)

        # Initialize agent positions and goals
        agent_poss = np.zeros((self.n_agents, 2))
        agent_vels = np.zeros((self.n_agents, 2))
        goal_poss = np.zeros((self.n_agents, 2))

        for i in range(self.n_agents):
            # Sample agent position
            agent_poss[i] = np.random.uniform(
                [-self.W_BORDER, -self.H_BORDER],
                [self.W_BORDER, self.H_BORDER],
                (2,)
            )

            # Make sure agent is not too close to crowd or other agents
            for j in range(self.n_crowd):
                while np.linalg.norm(agent_poss[i] - crowd_poss[j]) < self.SOCIAL_SPACE[1] * 2:
                    agent_poss[i] = np.random.uniform(
                        [-self.W_BORDER, -self.H_BORDER],
                        [self.W_BORDER, self.H_BORDER],
                        (2,)
                    )

            for j in range(i):
                while np.linalg.norm(agent_poss[i] - agent_poss[j]) < self.SOCIAL_SPACE[0] * 2:
                    agent_poss[i] = np.random.uniform(
                        [-self.W_BORDER, -self.H_BORDER],
                        [self.W_BORDER, self.H_BORDER],
                        (2,)
                    )

            # Sample goal position
            if self.one_goal:
                if i == 0:
                    goal_poss[i] = np.random.uniform(
                        [-self.W_BORDER, -self.H_BORDER],
                        [self.W_BORDER, self.H_BORDER],
                        (2,)
                    )
                    # Make sure goal is not too close to agent or crowd
                    while (np.linalg.norm(goal_poss[i] - agent_poss[i]) < self.WIDTH / 3 or
                           any(np.linalg.norm(goal_poss[i] - crowd_poss[j]) < self.SOCIAL_SPACE[1] * 2
                               for j in range(self.n_crowd))):
                        goal_poss[i] = np.random.uniform(
                            [-self.W_BORDER, -self.H_BORDER],
                            [self.W_BORDER, self.H_BORDER],
                            (2,)
                        )
                else:
                    goal_poss[i] = goal_poss[0]
            else:
                goal_poss[i] = np.random.uniform(
                    [-self.W_BORDER, -self.H_BORDER],
                    [self.W_BORDER, self.H_BORDER],
                    (2,)
                )
                # Make sure goal is not too close to agent or crowd
                while (np.linalg.norm(goal_poss[i] - agent_poss[i]) < self.WIDTH / 3 or
                       any(np.linalg.norm(goal_poss[i] - crowd_poss[j]) < self.SOCIAL_SPACE[1] * 2
                           for j in range(self.n_crowd))):
                    goal_poss[i] = np.random.uniform(
                        [-self.W_BORDER, -self.H_BORDER],
                        [self.W_BORDER, self.H_BORDER],
                        (2,)
                    )

        return agent_poss, agent_vels, goal_poss, crowd_poss, next_crowd_vels

    def _get_reward(self, actions: List[np.ndarray]) -> Tuple[List[float], Dict]:
        """
        Calculate rewards for all agents.

        Args:
            actions: List of actions for each agent

        Returns:
            Tuple containing:
            - List of rewards for each agent
            - Dictionary with additional reward information
        """
        rewards = []
        info = {}

        for i in range(self.n_agents):
            dg = np.linalg.norm(self._agent_poss[i] - self._goal_poss[i])

            # Goal reward
            if self._goal_reached[i]:
                Rg = self.Tc
            else:
                dg_old = np.linalg.norm(self._last_agent_poss[i] - self._goal_poss[i])
                dg_diff = dg_old - dg
                Rg = self.Cg * np.sign(dg_diff) * dg_diff ** 2

            # Collision reward
            if self._is_collided[i]:
                Rc = self.COLLISION_REWARD
            else:
                # Distance to crowd
                dist_crowd = np.linalg.norm(
                    self._agent_poss[i] - self._crowd_poss,
                    axis=-1
                )
                Rc = np.sum(
                    (1 - np.exp(self.Cc / dist_crowd)) *
                    (dist_crowd < self.SOCIAL_SPACE[1:1 + self.n_crowd] + self.PHYSICAL_SPACE[0])
                )

                # Distance to other agents
                for j in range(self.n_agents):
                    if i != j:
                        dist_agent = np.linalg.norm(self._agent_poss[i] - self._agent_poss[j])
                        if dist_agent < self.SOCIAL_SPACE[0] * 2:
                            Rc += (1 - np.exp(self.Cc / dist_agent)) * (dist_agent < self.SOCIAL_SPACE[0] * 2)

            # Wall reward
            dist_walls = np.array([
                max(self.W_BORDER - abs(self._agent_poss[i][0]), self.PHYSICAL_SPACE[0]),
                max(self.H_BORDER - abs(self._agent_poss[i][1]), self.PHYSICAL_SPACE[0]),
            ])
            Rw = np.sum(
                (1 - np.exp(self.Cc / dist_walls)) *
                (dist_walls < self.PHYSICAL_SPACE[0] * 2)
            )

            reward = Rg + Rc + Rw
            rewards.append(reward)

            info[f'agent_{i}'] = {
                'goal': Rg,
                'collision': Rc,
                'wall': Rw
            }

        return rewards, info

    def _get_obs(self, agent_idx: int) -> np.ndarray:
        """
        Get observation for a specific agent.

        Args:
            agent_idx: Index of the agent

        Returns:
            Observation for the specified agent
        """
        rel_goal_pos = self._goal_poss[agent_idx] - self._agent_poss[agent_idx]
        rel_goal_pos = self.c2p(rel_goal_pos) if self.polar else rel_goal_pos
        agent_vel = self.c2p(self._agent_vels[agent_idx]) if self.polar else self._agent_vels[agent_idx]

        if self.lidar:
            # Calculate LiDAR distances for this agent
            wall_or_max_distances = np.min([
                (self.W_BORDER - np.where(
                    self.RAY_COS > 0, self._agent_poss[agent_idx][0], -self._agent_poss[agent_idx][0]
                )) / np.abs(self.RAY_COS),
                (self.H_BORDER - np.where(
                    self.RAY_SIN > 0, self._agent_poss[agent_idx][1], -self._agent_poss[agent_idx][1]
                )) / np.abs(self.RAY_SIN)
            ], axis=0)

            if self.lidar_max is not None:
                wall_or_max_distances = np.minimum(
                    wall_or_max_distances,
                    np.ones_like(wall_or_max_distances) * self.lidar_max
                )

            # Check for intersections with crowd
            if self.n_crowd > 0:
                x_crowd_rel = self._crowd_poss[:, 0] - self._agent_poss[agent_idx][0]
                y_crowd_rel = self._crowd_poss[:, 1] - self._agent_poss[agent_idx][1]
                orthog_dist = np.abs(
                    np.outer(x_crowd_rel, self.RAY_SIN) -
                    np.outer(y_crowd_rel, self.RAY_COS)
                )
                all_rays_physical_space = np.repeat(
                    self.PHYSICAL_SPACE[1:1 + self.n_crowd],
                    orthog_dist.shape[-1]
                ).reshape(orthog_dist.shape)
                intersections_mask = orthog_dist <= all_rays_physical_space
                along_dist = np.outer(x_crowd_rel, self.RAY_COS) + np.outer(y_crowd_rel, self.RAY_SIN)
                orthog_to_intersect_dist = np.sqrt(np.maximum(
                    all_rays_physical_space ** 2 - orthog_dist ** 2, 0
                ))
                intersect_distances = np.where(
                    intersections_mask, along_dist - orthog_to_intersect_dist, np.inf
                )
                intersect_distances = np.where(
                    intersect_distances < self.lidar_max, intersect_distances, np.inf
                )
                min_intersect_distances = np.min(np.where(
                    intersect_distances > 0, intersect_distances, np.inf
                ), axis=0)
                ray_distances = np.minimum(min_intersect_distances, wall_or_max_distances)
            else:
                ray_distances = wall_or_max_distances

            # Check for intersections with other agents
            for j in range(self.n_agents):
                if j != agent_idx:
                    x_agent_rel = self._agent_poss[j][0] - self._agent_poss[agent_idx][0]
                    y_agent_rel = self._agent_poss[j][1] - self._agent_poss[agent_idx][1]
                    orthog_dist = np.abs(
                        x_agent_rel * self.RAY_SIN - y_agent_rel * self.RAY_COS
                    )
                    if orthog_dist <= self.PHYSICAL_SPACE[0]:
                        along_dist = x_agent_rel * self.RAY_COS + y_agent_rel * self.RAY_SIN
                        if 0 < along_dist < self.lidar_max:
                            ray_idx = np.argmin(np.abs(self.RAY_ANGLES - np.arctan2(y_agent_rel, x_agent_rel)))
                            ray_distances[ray_idx] = min(ray_distances[ray_idx], along_dist)

            self.ray_distances = ray_distances

            # Update last frames
            if not self.use_time_frame and not self.lidar_vel:
                if not np.any(self._last_frames[agent_idx]):
                    self._last_frames[agent_idx][list(range(len(self._last_frames[agent_idx])))] = np.array(ray_distances)
                else:
                    self._last_frames[agent_idx][:-1] = self._last_frames[agent_idx][1:]
                    self._last_frames[agent_idx][-1] = ray_distances
            elif self.lidar_vel:
                ray_velocities = np.zeros(ray_distances.shape)
                if self.n_crowd > 0:
                    vel_along_all_dir_all_crowd = np.einsum(
                        "ij,ij->i",
                        np.concatenate(
                            [np.array(list(zip(self.RAY_COS, self.RAY_SIN)))] * self.n_crowd
                        ),
                        np.repeat(self._crowd_vels, self.N_RAYS, axis=0)
                    )
                    vel_along_all_dir_all_crowd *= intersections_mask.flatten()
                    viable_distances = np.where(intersect_distances > 0, intersect_distances, np.inf)
                    crowd_min_dist_idx = np.argmin(viable_distances, axis=0)
                    vel_along_dir = vel_along_all_dir_all_crowd[
                        crowd_min_dist_idx * self.N_RAYS + np.arange(self.N_RAYS)
                    ]
                    intersection_mask_dir = min_intersect_distances != np.inf
                    ray_velocities = vel_along_dir * intersection_mask_dir

                # Add velocity from other agents
                for j in range(self.n_agents):
                    if j != agent_idx:
                        x_agent_rel = self._agent_poss[j][0] - self._agent_poss[agent_idx][0]
                        y_agent_rel = self._agent_poss[j][1] - self._agent_poss[agent_idx][1]
                        along_dist = x_agent_rel * self.RAY_COS + y_agent_rel * self.RAY_SIN
                        if 0 < along_dist < self.lidar_max:
                            ray_idx = np.argmin(np.abs(self.RAY_ANGLES - np.arctan2(y_agent_rel, x_agent_rel)))
                            agent_vel_along_ray = (
                                self._agent_vels[j][0] * self.RAY_COS[ray_idx] +
                                self._agent_vels[j][1] * self.RAY_SIN[ray_idx]
                            )
                            ray_velocities[ray_idx] = agent_vel_along_ray

                self._last_frames[agent_idx][0] = ray_distances
                self._last_frames[agent_idx][1] = ray_velocities
            else:
                if not np.any(self._last_frames[agent_idx]):
                    self._last_second_frames[agent_idx][list(range(len(self._last_second_frames[agent_idx])))]) = np.array([ray_distances])
                else:
                    self._last_second_frames[agent_idx][:-1] = self._last_second_frames[agent_idx][1:]
                    self._last_second_frames[agent_idx][-1] = ray_distances

                for i, ray in enumerate(range(self.N_RAYS)):
                    r_interp = interp.interp1d(
                        np.arange(self.frame_steps), self._last_second_frames[agent_idx][:, i]
                    )
                    self._last_frames[agent_idx][:, i] = r_interp(
                        np.linspace(0, self.frame_steps - 1, self._n_frames)
                    )

            if self.obs_noise:
                rel_goal_pos += np.random.normal(0, 0.02, size=len(rel_goal_pos))
                agent_vel += np.random.normal(0, 0.02, size=len(agent_vel))
                self._last_frames[agent_idx][0] += np.random.normal(
                    0, 0.04, size=len(self._last_frames[agent_idx][0])
                )
                self._last_frames[agent_idx][1] += np.random.normal(
                    0, 0.04, size=len(self._last_frames[agent_idx][1])
                )
                self._last_frames[agent_idx][0] *= np.random.random(
                    size=len(self._last_frames[agent_idx][0])
                ) > 0.05
                self._last_frames[agent_idx][1] *= np.random.random(
                    size=len(self._last_frames[agent_idx][1])
                ) > 0.05

            return np.concatenate([
                rel_goal_pos,
                agent_vel,
                self._last_frames[agent_idx].flatten()
            ]).astype(np.float32).flatten()
        else:
            # Non-LiDAR observation
            rel_crowd_poss = self._crowd_poss - self._agent_poss[agent_idx]
            rel_crowd_poss = self.c2p(rel_crowd_poss) if self.polar else rel_crowd_poss

            # Add relative positions of other agents
            rel_agent_poss = []
            rel_agent_vels = []
            for j in range(self.n_agents):
                if j != agent_idx:
                    rel_agent_pos = self._agent_poss[j] - self._agent_poss[agent_idx]
                    rel_agent_pos = self.c2p(rel_agent_pos) if self.polar else rel_agent_pos
                    rel_agent_vel = self._agent_vels[j]
                    rel_agent_vel = self.c2p(rel_agent_vel) if self.polar else rel_agent_vel
                    rel_agent_poss.extend(rel_agent_pos)
                    rel_agent_vels.extend(rel_agent_vel)

            dist_walls = np.array([
                [self.W_BORDER - self._agent_poss[agent_idx][0], self.W_BORDER + self._agent_poss[agent_idx][0]],
                [self.H_BORDER - self._agent_poss[agent_idx][1], self.H_BORDER + self._agent_poss[agent_idx][1]]
            ])

            return np.concatenate([
                rel_goal_pos,
                rel_crowd_poss.flatten(),
                agent_vel,
                self._crowd_vels.flatten(),
                rel_agent_poss,
                rel_agent_vels,
                dist_walls.flatten()
            ]).astype(np.float32).flatten()

    def _terminate(self, info: Dict) -> List[bool]:
        """Check if any agent has terminated."""
        return [self._is_collided[i] or self._goal_reached[i] for i in range(self.n_agents)]

    def _check_collisions(self) -> List[bool]:
        """
        Check for collisions for all agents.

        Returns:
            List of booleans indicating collision status for each agent
        """
        collisions = []

        for i in range(self.n_agents):
            # Check collision with crowd
            crowd_collision = any(
                np.linalg.norm(self._agent_poss[i] - crowd_pos) < self.PHYSICAL_SPACE[0] + self.PHYSICAL_SPACE[1]
                for crowd_pos in self._crowd_poss
            )

            # Check collision with other agents
            agent_collision = any(
                j != i and
                np.linalg.norm(self._agent_poss[i] - self._agent_poss[j]) < self.PHYSICAL_SPACE[0] * 2
                for j in range(self.n_agents)
            )

            # Check collision with walls
            wall_collision = (
                abs(self._agent_poss[i][0]) > self.W_BORDER - self.PHYSICAL_SPACE[0] or
                abs(self._agent_poss[i][1]) > self.H_BORDER - self.PHYSICAL_SPACE[0]
            )

            collisions.append(crowd_collision or agent_collision or wall_collision)

        return collisions

    def check_goal_reached(self) -> List[bool]:
        """
        Check if agents have reached their goals.

        Returns:
            List of booleans indicating goal status for each agent
        """
        return [
            np.linalg.norm(self._agent_poss[i] - self._goal_poss[i]) < self.GOAL_RADIUS
            for i in range(self.n_agents)
        ]

    def update_state(self, actions: List[np.ndarray]):
        """
        Update the state of all agents based on their actions.

        Args:
            actions: List of actions for each agent
        """
        for i in range(self.n_agents):
            if self.discrete_action:
                action = self._discrete2continuous(actions[i])
            else:
                action = actions[i]

            if self.velocity_control:
                self._agent_vels[i] = action
            else:
                self._agent_vels[i] += action * self._dt
                # Clip velocity
                vel_norm = np.linalg.norm(self._agent_vels[i])
                if vel_norm > self.AGENT_MAX_VEL:
                    self._agent_vels[i] = self._agent_vels[i] / vel_norm * self.AGENT_MAX_VEL

            # Update position
            self._last_agent_poss[i] = self._agent_poss[i].copy()
            self._agent_poss[i] += self._agent_vels[i] * self._dt

    def update_crowd(self):
        """Update the positions of crowd members."""
        self._crowd_poss += self._crowd_vels * self._dt

        if not self.const_vel:
            for i in range(self.n_crowd):
                self._planned_crowd_vels[i] = np.delete(self._planned_crowd_vels[i], 0, 0)
                if len(self._planned_crowd_vels[i]) == 0:
                    if not self.one_goal:
                        self._crowd_goal_poss[i], self._planned_crowd_vels[i], _ = self._gen_crowd_goal_and_plan(self._crowd_poss[i])
                        self._planned_crowd_vels[i] = self._planned_crowd_vels[i][0]
                    else:
                        self._planned_crowd_vels[i] = np.zeros((100, 2))
                self._crowd_vels[i] = self._planned_crowd_vels[i][0]

    def step(
        self,
        actions: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, ObsType], List[float], List[bool], List[bool], Dict]:
        """
        Execute one time step for all agents.

        Args:
            actions: Dictionary mapping agent IDs to actions

        Returns:
            Tuple containing:
            - Dictionary of observations for each agent
            - List of rewards for each agent
            - List of termination flags for each agent
            - List of truncation flags for each agent
            - Dictionary with additional information
        """
        # Convert actions dict to list
        action_list = [actions[f'agent_{i}'] for i in range(self.n_agents)]

        # Store actions
        for i in range(self.n_agents):
            self.exec_actions[i].append(action_list[i])

        # Update agent states
        self.update_state(action_list)

        # Store previous crowd positions
        self._last_crowd_poss = self._crowd_poss.copy()

        # Update crowd
        self.update_crowd()

        # Update trajectories
        for i in range(self.n_agents):
            self.exec_trajs[i].append(self._agent_poss[i].copy())

        # Check goal reached and collisions
        self._goal_reached = self.check_goal_reached()
        self._is_collided = self._check_collisions()

        # Calculate rewards
        rewards, reward_info = self._get_reward(action_list)

        # Update step count
        self._steps += 1
        self._traj_index += 1

        # Check termination
        terminated = self._terminate(reward_info)
        truncated = [False] * self.n_agents

        # Get observations for all agents
        observations = {}
        for i in range(self.n_agents):
            observations[f'agent_{i}'] = self._get_obs(i)

        # Prepare info dictionary
        info = {
            'agent_positions': self._agent_poss.copy(),
            'agent_velocities': self._agent_vels.copy(),
            'goal_positions': self._goal_poss.copy(),
            'crowd_positions': self._crowd_poss.copy(),
            'crowd_velocities': self._crowd_vels.copy(),
            'rewards': reward_info,
            'terminated': terminated,
            'truncated': truncated
        }

        return observations, rewards, terminated, truncated, info

    def render(self):
        """Render the environment with all agents."""
        if self.fig is None:
            # Create base figure
            plt.ion()
            self.fig = plt.figure()
            ax = self.fig.add_subplot(1, 1, 1)

            # Set limits
            ax.set_xlim(-self.W_BORDER - 1, self.W_BORDER + 1)
            ax.set_ylim(-self.H_BORDER - 1, self.H_BORDER + 1)

            # LiDAR rays for each agent
            if self.lidar:
                self.lidar_rays = []
                for agent_idx in range(self.n_agents):
                    agent_rays = []
                    for angle in self.RAY_ANGLES:
                        agent_rays.append(ax.arrow(
                            self._agent_poss[agent_idx][0], self._agent_poss[agent_idx][1],
                            0, 0,  # Will be updated in rendering
                            head_width=0.0,
                            ec=(0.5, 0.5, 0.5, 0.3),
                            linestyle="--"
                        ))
                    self.lidar_rays.append(agent_rays)

            # Agent and crowd velocity arrows
            self.vel_agents = []
            for i in range(self.n_agents):
                self.vel_agents.append(ax.arrow(
                    self._agent_poss[i][0], self._agent_poss[i][1],
                    self._agent_vels[i][0], self._agent_vels[i][1],
                    head_width=self.PERSONAL_SPACE[0] / 4,
                    overhang=1,
                    head_length=0.2,
                    ec="g"
                ))

            self.vel_crowd = []
            for i in range(self.max_n_crowd):
                if i < self.n_crowd:
                    x, y = self._crowd_poss[i][0], self._crowd_poss[i][1]
                    dx, dy = self._crowd_vels[i][0], self._crowd_vels[i][1]
                else:
                    x, y, dx, dy = 100, 100, 1, 1
                self.vel_crowd.append(ax.arrow(
                    x, y, dx, dy,
                    head_width=self.PERSONAL_SPACE[i + 1] / 4,
                    overhang=1,
                    head_length=0.2,
                    ec="r"
                ))

            # Agent physical spaces
            self.space_agents = []
            for i in range(self.n_agents):
                space_agent = plt.Circle(
                    tuple(self._agent_poss[i]), self.PHYSICAL_SPACE[0], color="g", alpha=0.5
                )
                ax.add_patch(space_agent)
                self.space_agents.append(space_agent)

            # Crowd spaces
            self.ScS_crowd = []
            self.PrS_crowd = []
            self.PhS_crowd = []
            for i, (soc, per, phy) in enumerate(zip(
                self.SOCIAL_SPACE[1:], self.PERSONAL_SPACE[1:], self.PHYSICAL_SPACE[1:]
            )):
                pos = self._crowd_poss[i] if i < self.n_crowd else np.array([-100, -100])
                if not self.one_way:
                    self.ScS_crowd.append(
                        plt.Circle(pos, soc, color="r", fill=False, linestyle="--")
                    )
                    ax.add_patch(self.ScS_crowd[-1])
                    self.PrS_crowd.append(
                        plt.Circle(pos, per, color="r", fill=False)
                    )
                    ax.add_patch(self.PrS_crowd[-1])
                self.PhS_crowd.append(
                    plt.Circle(pos, phy, color="r", alpha=0.5)
                )
                ax.add_patch(self.PhS_crowd[-1])

            # Crowd goal positions
            if not self.const_vel:
                self.crowd_goal_points = []
                for i in range(self.max_n_crowd):
                    if i < self.n_crowd:
                        g = self._crowd_goal_poss[i]
                    else:
                        g = np.array([100, 100])
                    self.crowd_goal_points.append(ax.plot(g[0], g[1], 'yx')[0])

            # Agent goals
            self.goal_points = []
            for i in range(self.n_agents):
                goal_point, = ax.plot(
                    self._goal_poss[i][0], self._goal_poss[i][1], 'gx', markersize=40
                )
                self.goal_points.append(goal_point)

            # Trajectories
            self.trajectory_lines = []
            for i in range(self.n_agents):
                trajectory_line, = ax.plot(
                    np.array(self.exec_trajs[i])[:, 0], np.array(self.exec_trajs[i])[:, 1], "k"
                )
                self.trajectory_lines.append(trajectory_line)

            # Walls
            ax.axvspan(self.W_BORDER, self.W_BORDER + 100, hatch='.')
            ax.axvspan(-self.W_BORDER - 100, -self.W_BORDER, hatch='.')
            ax.axhspan(self.H_BORDER, self.H_BORDER + 100, hatch='.')
            ax.axhspan(-self.H_BORDER - 100, -self.H_BORDER, hatch='.')
            ax.set_aspect(1.0)

            # Walls penalization
            border_penalization = self.PHYSICAL_SPACE[0] * 2
            ax.add_patch(plt.Rectangle(
                (
                    -self.W_BORDER + border_penalization,
                    -self.H_BORDER + border_penalization
                ),
                2 * (self.W_BORDER - border_penalization),
                2 * (self.H_BORDER - border_penalization),
                fill=False, linestyle=":", edgecolor="r", linewidth=0.7
            ))

            self.fig.show()
            input()

        # Update title
        self.fig.suptitle(f"Iteration: {self._steps}")

        # Update agent positions and velocities
        for i in range(self.n_agents):
            self.vel_agents[i].set_data(
                x=self._agent_poss[i][0], y=self._agent_poss[i][1],
                dx=self._agent_vels[i][0], dy=self._agent_vels[i][1]
            )
            self.space_agents[i].center = self._agent_poss[i]
            self.goal_points[i].set_data(self._goal_poss[i][0], self._goal_poss[i][1])

            if len(self.exec_trajs[i]) > 0:
                self.trajectory_lines[i].set_data(
                    np.array(self.exec_trajs[i])[:, 0],
                    np.array(self.exec_trajs[i])[:, 1]
                )

        # Update crowd
        for i, member in enumerate(self._crowd_poss):
            if not self.one_way:
                self.ScS_crowd[i].center = member
                self.PrS_crowd[i].center = member
            self.PhS_crowd[i].center = member

            if not self.const_vel:
                self.crowd_goal_points[i].set_data(
                    self._crowd_goal_poss[i][0], self._crowd_goal_poss[i][1]
                )

        for i in range(self.n_crowd):
            self.vel_crowd[i].set_data(
                x=self._crowd_poss[i][0], y=self._crowd_poss[i][1],
                dx=self._crowd_vels[i][0], dy=self._crowd_vels[i][1]
            )

        # Update LiDAR rays
        if self.lidar:
            for agent_idx in range(self.n_agents):
                for i, (angle, distance) in enumerate(zip(self.RAY_ANGLES, self.ray_distances)):
                    self.lidar_rays[agent_idx][i].set_data(
                        x=self._agent_poss[agent_idx][0],
                        y=self._agent_poss[agent_idx][1],
                        dx=distance * np.cos(angle),
                        dy=distance * np.sin(angle)
                    )

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()