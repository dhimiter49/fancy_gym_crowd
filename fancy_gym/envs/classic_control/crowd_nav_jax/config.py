"""Static configuration for the JAX crowd-navigation environments."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CrowdNavConfig:
    """Static (compile-time) configuration for :class:`CrowdNavJax`.

    Args:
        mode: ``"const"`` for a controlled agent and constant-velocity crowd,
            ``"static"`` for a controlled agent and static obstacles, or
            ``"multi"`` for a crowd in which every member is policy-controlled.
        n_crowd: Number of uncontrolled crowd members/obstacles. Must be zero
            in ``"multi"`` mode.
        n_agents: Number of controlled agents. Must be one outside ``"multi"``
            mode.
        width: Arena width in meters.
        height: Arena height in meters.
        dt: Simulation time step in seconds.
        max_episode_steps: Time-limit truncation horizon.
        interceptor_percentage: Lateral scale used for the first crowd sample.
        velocity_control: If true, actions are desired Cartesian velocities;
            otherwise they are Cartesian accelerations.
        sequence_obs: Use the legacy sequence-observation ordering.
        continuous_collision: Check collisions along the movement segment
            instead of only at the end of the step.
        collision_substep_dt: Approximate collision-checking resolution.
        agent_radius: Physical radius of each controlled agent.
        crowd_radius: Physical radius of each uncontrolled crowd member.
        agent_max_vel: Maximum controlled-agent speed in m/s.
        crowd_max_vel: Maximum constant-crowd speed in m/s.
        max_acc: Maximum controlled-agent acceleration in m/s^2.
        min_radius: Legacy minimum radius used by the reward coefficient.
        max_radius: Legacy maximum radius used by the reward coefficient.
        collision_reward: Reward/penalty assigned on collision. The goal reward
            is its negation, matching the NumPy environment.
        one_goal: In multi-agent mode, keep goals fixed after they are reached.
            If false, reached agents receive a new random goal.
        auto_reset: Reset an environment immediately after termination or
            truncation. The final observation is returned in
            ``info["final_observation"]``.
        max_reset_attempts: Maximum rejection iterations per sampled position.
            If no candidate satisfies all constraints, the highest-scoring
            candidate is returned instead of looping forever. Strict clearance
            is therefore not guaranteed for pathological arena/crowd configs.
        dtype: ``"float32"`` (default) or ``"float64"``. Float64 requires
            ``jax.config.update("jax_enable_x64", True)`` before array creation.

    The implementation intentionally has fixed shapes. Arena dimensions, agent
    counts, observation mode, and control mode are static and changing them
    creates a new JIT compilation.
    """

    mode: str = "const"
    n_crowd: int = 6
    n_agents: int = 1
    width: float = 20.0
    height: float = 8.0
    dt: float = 0.1
    max_episode_steps: int = 100
    interceptor_percentage: float = 2.0
    velocity_control: bool = False
    sequence_obs: bool = False
    continuous_collision: bool = True
    collision_substep_dt: float = 0.01
    agent_radius: float = 0.4
    crowd_radius: float = 0.4
    agent_max_vel: float = 1.0
    crowd_max_vel: float = 1.5
    max_acc: float = 10.0
    min_radius: float = 0.2
    max_radius: float = 1.0
    collision_reward: float = -10.0
    one_goal: bool = False
    auto_reset: bool = True
    max_reset_attempts: int = 100
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.mode not in ("const", "static", "multi"):
            raise ValueError("mode must be 'const', 'static', or 'multi'")
        if self.mode == "multi":
            if self.n_agents < 1:
                raise ValueError("multi mode requires n_agents >= 1")
            if self.n_crowd != 0:
                raise ValueError("multi mode uses n_agents and requires n_crowd=0")
        else:
            if self.n_agents != 1:
                raise ValueError("const and static modes require n_agents=1")
            if self.n_crowd < 0:
                raise ValueError("n_crowd must be non-negative")
        largest_radius = max(self.agent_radius, self.crowd_radius)
        if self.width <= 2.4 * largest_radius or self.height <= 2.4 * largest_radius:
            raise ValueError("arena dimensions are too small for the configured radii")
        if self.mode in ("const", "static"):
            min_goal_distance = 2.0 * (self.agent_radius + 1.0)
            # A sufficient condition for every sampled agent position to have
            # a nonzero-probability goal region at the required distance.
            required_extent = 2.0 * (min_goal_distance + self.agent_radius)
            if max(self.width, self.height) <= required_extent:
                raise ValueError(
                    "arena is too small for const/static goal sampling; "
                    f"max(width, height) must exceed {required_extent}"
                )
        if self.mode in ("const", "static") and self.n_crowd > 0:
            # A center-spawned agent/goal is the hardest single-clearance case:
            # every crowd candidate is at most this half-diagonal away.
            crowd_half_width = max(
                0.0, self.width / 2.0 - 1.2 * self.crowd_radius
            )
            crowd_half_height = max(
                0.0, self.height / 2.0 - 1.2 * self.crowd_radius
            )
            crowd_half_diagonal = math.hypot(crowd_half_width, crowd_half_height)
            if crowd_half_diagonal <= self.min_spawn_dist:
                raise ValueError(
                    "arena is too small for crowd spawn min_spawn_dist="
                    f"{self.min_spawn_dist} from a center-spawned agent"
                )
            social_space = self.crowd_radius + 1.5
            if crowd_half_diagonal <= social_space:
                raise ValueError(
                    "arena is too small for crowd/goal social-space sampling "
                    "from a center-spawned goal"
                )
        if self.interceptor_percentage < 0.0:
            raise ValueError("interceptor_percentage must be non-negative")
        if not isinstance(self.max_reset_attempts, int) or self.max_reset_attempts < 1:
            raise ValueError("max_reset_attempts must be a positive integer")
        if self.dt <= 0.0 or self.collision_substep_dt <= 0.0:
            raise ValueError("dt and collision_substep_dt must be positive")
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least one")
        if min(
            self.agent_radius,
            self.crowd_radius,
            self.agent_max_vel,
            self.crowd_max_vel,
            self.max_acc,
            self.min_radius,
            self.max_radius,
        ) <= 0.0:
            raise ValueError("radii, velocities, accelerations, and reward radii must be positive")
        if self.min_radius > self.max_radius:
            raise ValueError("min_radius cannot exceed max_radius")
        if self.collision_reward >= 0.0:
            raise ValueError("collision_reward must be negative")
        if 1.0 - self.collision_reward / self.max_episode_steps <= 0.0:
            raise ValueError("collision_reward and max_episode_steps produce an invalid reward coefficient")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")

    @property
    def controlled_agents(self) -> int:
        """Number of policy-controlled agents in one environment."""
        return self.n_agents if self.mode == "multi" else 1

    @property
    def obstacles(self) -> int:
        """Number of uncontrolled crowd members/obstacles in one environment."""
        return 0 if self.mode == "multi" else self.n_crowd

    @property
    def collision_coefficient(self) -> float:
        """Legacy ``Cc`` social/collision reward coefficient."""
        return float(
            2.0
            * (self.min_radius + self.max_radius)
            * math.log(1.0 - self.collision_reward / self.max_episode_steps)
        )

    @property
    def goal_distance_coefficient(self) -> float:
        """Legacy ``Cg`` goal-distance reward coefficient."""
        return float(
            -self.collision_reward
            / (self.agent_max_vel * self.dt) ** 2
            / self.max_episode_steps
        )

    @property
    def goal_reward(self) -> float:
        """Reward for reaching a goal (the negated collision reward)."""
        return -self.collision_reward

    @property
    def min_spawn_dist(self) -> float:
        """Minimum agent-to-crowd spawn distance used by the legacy environment."""
        largest_radius = max(self.agent_radius, self.crowd_radius)
        return max(2.0 * self.crowd_max_vel, 2.0 * largest_radius + 1.0)
