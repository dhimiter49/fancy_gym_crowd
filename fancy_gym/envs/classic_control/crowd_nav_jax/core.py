"""Functional, fixed-shape JAX dynamics for crowd navigation.

The functions in this module operate on one environment. :class:`CrowdNavJax`
uses ``jax.vmap`` to batch them and ``jax.jit`` to compile reset and step.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import CrowdNavConfig


class CrowdNavState(NamedTuple):
    """Dynamic state of one environment (before batching).

    Controlled-agent arrays have shape ``[n_agents, 2]``. Uncontrolled crowd
    arrays have shape ``[n_crowd, 2]`` and are empty in multi-agent mode.
    ``last_*`` arrays contain the positions at the beginning of the latest
    step and are used for rewards and continuous collision detection.
    """

    key: jax.Array
    agent_pos: jax.Array
    agent_vel: jax.Array
    goal_pos: jax.Array
    crowd_pos: jax.Array
    crowd_vel: jax.Array
    last_agent_pos: jax.Array
    last_crowd_pos: jax.Array
    steps: jax.Array
    goal_reached: jax.Array
    collided: jax.Array


def _dtype(config: CrowdNavConfig):
    if config.dtype == "float64":
        if not jax.config.jax_enable_x64:
            raise ValueError(
                "float64 core functions require jax.config.update("
                "'jax_enable_x64', True)"
            )
        return jnp.float64
    return jnp.float32


def _empty_crowd(config: CrowdNavConfig):
    return jnp.zeros((0, 2), dtype=_dtype(config))


def _other_indices(n_agents: int) -> jax.Array:
    """Static ``[agent, other]`` indices, preserving legacy agent ordering."""
    indices = [[j for j in range(n_agents) if j != i] for i in range(n_agents)]
    return jnp.asarray(indices, dtype=jnp.int32).reshape(n_agents, n_agents - 1)


def _wall_distances(positions: jax.Array, config: CrowdNavConfig) -> jax.Array:
    """Return four wall distances in legacy flattening order."""
    half_width = config.width / 2.0
    half_height = config.height / 2.0
    return jnp.stack(
        (
            half_width - positions[..., 0],
            half_width + positions[..., 0],
            half_height - positions[..., 1],
            half_height + positions[..., 1],
        ),
        axis=-1,
    )


def _observe(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    if config.mode == "multi":
        return _observe_multi(state, config)

    agent_pos = state.agent_pos[0]
    agent_vel = state.agent_vel[0]
    rel_goal = state.goal_pos[0] - agent_pos
    rel_crowd = state.crowd_pos - agent_pos
    walls = _wall_distances(agent_pos, config).reshape(-1)

    if config.sequence_obs:
        if config.mode == "static":
            parts = (agent_pos, rel_goal, rel_crowd.reshape(-1), agent_vel)
        else:
            crowd_sequence = jnp.concatenate(
                (rel_crowd, state.crowd_vel), axis=-1
            ).reshape(-1)
            parts = (
                agent_pos,
                agent_vel,
                rel_goal,
                jnp.zeros((2,), dtype=_dtype(config)),
                crowd_sequence,
            )
    elif config.mode == "static":
        parts = (rel_goal, rel_crowd.reshape(-1), agent_vel, walls)
    else:
        parts = (
            rel_goal,
            rel_crowd.reshape(-1),
            agent_vel,
            state.crowd_vel.reshape(-1),
            walls,
        )
    return jnp.concatenate(parts).astype(_dtype(config))


def _observe_multi(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    n_agents = config.n_agents
    other_indices = _other_indices(n_agents)
    other_pos = state.agent_pos[other_indices]
    other_vel = state.agent_vel[other_indices]
    rel_other = other_pos - state.agent_pos[:, None, :]
    rel_goal = state.goal_pos - state.agent_pos
    walls = _wall_distances(state.agent_pos, config)

    if config.sequence_obs:
        other_sequence = jnp.concatenate(
            (rel_other, other_vel), axis=-1
        ).reshape(n_agents, -1)
        parts = (
            state.agent_pos,
            state.agent_vel,
            rel_goal,
            jnp.zeros_like(state.agent_vel),
            other_sequence,
            jnp.full(
                (n_agents, 1), config.agent_radius, dtype=_dtype(config)
            ),
        )
    else:
        parts = (
            rel_goal,
            rel_other.reshape(n_agents, -1),
            state.agent_vel,
            other_vel.reshape(n_agents, -1),
            walls,
        )
    return jnp.concatenate(parts, axis=-1).astype(_dtype(config))


def _uniform_agent_position(key: jax.Array, config: CrowdNavConfig) -> jax.Array:
    radius = config.agent_radius
    low = jnp.asarray(
        [-config.width / 2.0 + 1.2 * radius, -config.height / 2.0 + 1.2 * radius],
        dtype=_dtype(config),
    )
    high = -low
    return jax.random.uniform(key, (2,), dtype=_dtype(config), minval=low, maxval=high)


def _uniform_crowd_position(key: jax.Array, config: CrowdNavConfig) -> jax.Array:
    radius = config.crowd_radius
    low = jnp.asarray(
        [-config.width / 2.0 + 1.2 * radius, -config.height / 2.0 + 1.2 * radius],
        dtype=_dtype(config),
    )
    high = -low
    return jax.random.uniform(key, (2,), dtype=_dtype(config), minval=low, maxval=high)


def _uniform_goal_position(key: jax.Array, config: CrowdNavConfig) -> jax.Array:
    radius = config.agent_radius
    low = jnp.asarray(
        [-config.width / 2.0 + radius, -config.height / 2.0 + radius],
        dtype=_dtype(config),
    )
    high = -low
    return jax.random.uniform(key, (2,), dtype=_dtype(config), minval=low, maxval=high)


def _sample_until_valid(key, sample_fn, valid_fn, score_fn, max_attempts):
    """Bounded rejection sampling with a best-candidate fallback.

    ``sample_fn`` receives a PRNG key and attempt number; ``valid_fn`` and
    ``score_fn`` receive the candidate and attempt number. Higher scores
    indicate better constraint clearance. If the attempt cap is reached, the
    highest-scoring candidate is returned so an unsatisfiable configuration
    cannot deadlock a JIT-compiled batch.
    """
    key, subkey = jax.random.split(key)
    attempts = jnp.asarray(0, dtype=jnp.int32)
    candidate = sample_fn(subkey, attempts)
    valid = valid_fn(candidate, attempts)
    best_score = score_fn(candidate, attempts)
    initial = (key, candidate, attempts, valid, candidate, best_score)

    def cond(carry):
        return jnp.logical_not(carry[3]) & (carry[2] < max_attempts)

    def body(carry):
        key, _, attempts, _, best_candidate, best_score = carry
        key, subkey = jax.random.split(key)
        attempts = attempts + 1
        candidate = sample_fn(subkey, attempts)
        valid = valid_fn(candidate, attempts)
        score = score_fn(candidate, attempts)
        best_candidate = jnp.where(
            score > best_score, candidate, best_candidate
        )
        best_score = jnp.maximum(best_score, score)
        return key, candidate, attempts, valid, best_candidate, best_score

    key, candidate, _, valid, best_candidate, _ = jax.lax.while_loop(
        cond, body, initial
    )
    return key, jnp.where(valid, candidate, best_candidate)


def _constant_crowd_velocities(key, crowd_pos, config: CrowdNavConfig):
    if config.mode != "const" or config.n_crowd == 0:
        return key, jnp.zeros_like(crowd_pos)

    key, subkey = jax.random.split(key)
    keys = jax.random.split(subkey, config.n_crowd)

    def velocity(sample_key, position):
        speed_key, right_angle_key, left_angle_key = jax.random.split(sample_key, 3)
        speed = jax.random.uniform(
            speed_key,
            (),
            dtype=_dtype(config),
            minval=0.5,
            maxval=config.crowd_max_vel,
        )
        right_angle = jax.random.uniform(
            right_angle_key,
            (),
            dtype=_dtype(config),
            minval=5.0 * jnp.pi / 6.0,
            maxval=7.0 * jnp.pi / 6.0,
        )
        left_angle = jax.random.uniform(
            left_angle_key,
            (),
            dtype=_dtype(config),
            minval=-jnp.pi / 6.0,
            maxval=jnp.pi / 6.0,
        )
        angle = jnp.where(position[0] >= 0.0, right_angle, left_angle)
        return speed * jnp.asarray((jnp.cos(angle), jnp.sin(angle)), dtype=_dtype(config))

    return key, jax.vmap(velocity)(keys, crowd_pos)


def _reset_single_agent(key, config: CrowdNavConfig):
    key, subkey = jax.random.split(key)
    agent_pos = _uniform_agent_position(subkey, config)
    min_goal_distance = 2.0 * (config.agent_radius + 1.0)

    key, goal_pos = _sample_until_valid(
        key,
        lambda sample_key, _: _uniform_goal_position(sample_key, config),
        lambda candidate, _: jnp.linalg.norm(candidate - agent_pos) >= min_goal_distance,
        lambda candidate, _: jnp.linalg.norm(candidate - agent_pos),
        config.max_reset_attempts,
    )

    crowd_positions = []
    personal_space = config.crowd_radius + 1.0
    social_space = config.crowd_radius + 1.5
    for index in range(config.n_crowd):
        def sample_crowd(sample_key, attempts, index=index):
            uniform_key, interceptor_key = jax.random.split(sample_key)
            uniform_pos = _uniform_crowd_position(uniform_key, config)
            direction = goal_pos - agent_pos
            angle = jnp.arctan2(direction[1], direction[0])
            rotation = jnp.asarray(
                (
                    (jnp.cos(angle), -jnp.sin(angle)),
                    (jnp.sin(angle), jnp.cos(angle)),
                ),
                dtype=_dtype(config),
            )
            random_offset = (
                jax.random.uniform(
                    interceptor_key, (2,), dtype=_dtype(config)
                )
                - 0.5
            ) * personal_space
            random_offset = random_offset * jnp.asarray(
                (1.0, config.interceptor_percentage), dtype=_dtype(config)
            )
            interceptor_pos = (
                agent_pos + direction / 2.0 + rotation @ random_offset
            )
            use_interceptor = (index == 0) & (attempts == 0)
            return jnp.where(use_interceptor, interceptor_pos, uniform_pos)

        def valid_crowd(candidate, attempts, index=index):
            agent_ok = (
                jnp.linalg.norm(candidate - agent_pos) > config.min_spawn_dist
            )
            goal_ok = jnp.linalg.norm(candidate - goal_pos) > social_space
            if index == 0:
                crowd_ok = jnp.asarray(True)
            else:
                previous = jnp.stack(crowd_positions)
                crowd_ok = jnp.all(
                    jnp.linalg.norm(candidate - previous, axis=-1)
                    >= 2.0 * personal_space
                )
            return agent_ok & goal_ok & (crowd_ok | (attempts > 30))

        def score_crowd(candidate, _, index=index):
            score = jnp.minimum(
                jnp.linalg.norm(candidate - agent_pos) / config.min_spawn_dist,
                jnp.linalg.norm(candidate - goal_pos) / social_space,
            )
            if index > 0:
                previous = jnp.stack(crowd_positions)
                crowd_clearance = jnp.min(
                    jnp.linalg.norm(candidate - previous, axis=-1)
                    / (2.0 * personal_space)
                )
                score = jnp.minimum(score, crowd_clearance)
            return score

        key, crowd_pos = _sample_until_valid(
            key,
            sample_crowd,
            valid_crowd,
            score_crowd,
            config.max_reset_attempts,
        )
        crowd_positions.append(crowd_pos)

    if crowd_positions:
        crowd_pos = jnp.stack(crowd_positions)
        key, subkey = jax.random.split(key)
        permutation = jax.random.permutation(subkey, config.n_crowd)
        crowd_pos = crowd_pos[permutation]
    else:
        crowd_pos = _empty_crowd(config)

    key, crowd_vel = _constant_crowd_velocities(key, crowd_pos, config)
    agent_pos = agent_pos[None, :]
    goal_pos = goal_pos[None, :]
    state = CrowdNavState(
        key=key,
        agent_pos=agent_pos,
        agent_vel=jnp.zeros_like(agent_pos),
        goal_pos=goal_pos,
        crowd_pos=crowd_pos,
        crowd_vel=crowd_vel,
        last_agent_pos=agent_pos,
        last_crowd_pos=crowd_pos,
        steps=jnp.asarray(0, dtype=jnp.int32),
        goal_reached=jnp.zeros((1,), dtype=jnp.bool_),
        collided=jnp.zeros((1,), dtype=jnp.bool_),
    )
    return state


def _reset_multi(key, config: CrowdNavConfig):
    positions = []
    personal_space = config.agent_radius + 1.0
    for index in range(config.n_agents):
        def valid_position(candidate, attempts, index=index):
            if index == 0:
                return jnp.asarray(True)
            previous = jnp.stack(positions)
            separated = jnp.all(
                jnp.linalg.norm(candidate - previous, axis=-1)
                >= 2.0 * personal_space
            )
            return separated | (attempts > 30)

        def score_position(candidate, _, index=index):
            if index == 0:
                return jnp.asarray(0.0, dtype=_dtype(config))
            previous = jnp.stack(positions)
            return jnp.min(jnp.linalg.norm(candidate - previous, axis=-1))

        key, position = _sample_until_valid(
            key,
            lambda sample_key, _: _uniform_agent_position(sample_key, config),
            valid_position,
            score_position,
            config.max_reset_attempts,
        )
        positions.append(position)

    agent_pos = jnp.stack(positions)
    key, subkey = jax.random.split(key)
    goal_keys = jax.random.split(subkey, config.n_agents)
    goal_pos = jax.vmap(
        lambda goal_key: _uniform_goal_position(goal_key, config)
    )(goal_keys)
    crowd_pos = _empty_crowd(config)
    state = CrowdNavState(
        key=key,
        agent_pos=agent_pos,
        agent_vel=jnp.zeros_like(agent_pos),
        goal_pos=goal_pos,
        crowd_pos=crowd_pos,
        crowd_vel=jnp.zeros_like(crowd_pos),
        last_agent_pos=agent_pos,
        last_crowd_pos=crowd_pos,
        steps=jnp.asarray(0, dtype=jnp.int32),
        goal_reached=jnp.zeros((config.n_agents,), dtype=jnp.bool_),
        collided=jnp.zeros((config.n_agents,), dtype=jnp.bool_),
    )
    return state


def observe_single(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    """Compute the observation of one environment without advancing it."""
    return _observe(state, config)


def reset_single(key: jax.Array, config: CrowdNavConfig):
    """Reset one environment and return ``(state, observation)``."""
    if config.mode == "multi":
        state = _reset_multi(key, config)
    else:
        state = _reset_single_agent(key, config)
    return state, observe_single(state, config)


def _clip_norm(vectors: jax.Array, maximum: float) -> jax.Array:
    norms = jnp.linalg.norm(vectors, axis=-1, keepdims=True)
    scale = jnp.minimum(1.0, maximum / jnp.maximum(norms, 1e-12))
    return vectors * scale


def _update_controlled(state: CrowdNavState, action: jax.Array, config: CrowdNavConfig):
    action = jnp.asarray(action, dtype=_dtype(config))
    expected_shape = (
        (config.n_agents, 2) if config.mode == "multi" else (2,)
    )
    if action.shape != expected_shape:
        raise ValueError(f"expected action shape {expected_shape}, got {action.shape}")

    positions = state.agent_pos if config.mode == "multi" else state.agent_pos[0]
    velocities = state.agent_vel if config.mode == "multi" else state.agent_vel[0]

    if config.velocity_control:
        acceleration = _clip_norm(
            (action - velocities) / config.dt, config.max_acc
        )
        new_velocities = _clip_norm(
            velocities + acceleration * config.dt, config.agent_max_vel
        )
        new_positions = positions + (velocities + new_velocities) * config.dt / 2.0
    elif config.mode == "multi":
        acceleration = _clip_norm(action, config.max_acc)
        # Preserve the legacy multi-agent semi-implicit Euler ordering.
        new_positions = (
            positions
            + velocities * config.dt
            + acceleration * 0.5 * config.dt ** 2
        )
        new_velocities = _clip_norm(
            velocities + acceleration * config.dt, config.agent_max_vel
        )
    else:
        acceleration = _clip_norm(action, config.max_acc)
        new_velocities = _clip_norm(
            velocities + acceleration * config.dt, config.agent_max_vel
        )
        new_positions = positions + (velocities + new_velocities) * config.dt / 2.0

    bounds = jnp.asarray(
        (config.width / 2.0, config.height / 2.0), dtype=_dtype(config)
    )
    new_positions = jnp.clip(new_positions, -bounds, bounds)
    if config.mode != "multi":
        new_positions = new_positions[None, :]
        new_velocities = new_velocities[None, :]
    return new_positions, new_velocities


def _position_samples(last, current, config: CrowdNavConfig):
    if not config.continuous_collision:
        return current[None, ...]
    subdivisions = max(1, int(config.dt / config.collision_substep_dt))
    alphas = jnp.linspace(0.0, 1.0, subdivisions + 1, dtype=_dtype(config))
    alpha_shape = (subdivisions + 1,) + (1,) * last.ndim
    return last[None, ...] + alphas.reshape(alpha_shape) * (current - last)[None, ...]


def _collision_flags(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    bounds = jnp.asarray(
        (config.width / 2.0, config.height / 2.0), dtype=_dtype(config)
    )
    wall_collision = jnp.any(
        jnp.abs(state.agent_pos) > bounds - config.agent_radius, axis=-1
    )

    if config.mode == "multi":
        samples = _position_samples(
            state.last_agent_pos, state.agent_pos, config
        )
        distances = jnp.linalg.norm(
            samples[:, :, None, :] - samples[:, None, :, :], axis=-1
        )
        pair_collision = distances < 2.0 * config.agent_radius
        not_self = jnp.logical_not(jnp.eye(config.n_agents, dtype=jnp.bool_))
        pair_collision = jnp.any(pair_collision, axis=0) & not_self
        crowd_collision = jnp.any(pair_collision, axis=-1)
    else:
        agent_samples = _position_samples(
            state.last_agent_pos, state.agent_pos, config
        )
        crowd_samples = _position_samples(
            state.last_crowd_pos, state.crowd_pos, config
        )
        distances = jnp.linalg.norm(
            agent_samples[:, 0:1, :] - crowd_samples, axis=-1
        )
        collision_distance = config.agent_radius + config.crowd_radius
        crowd_collision = jnp.any(distances < collision_distance)
        crowd_collision = jnp.reshape(crowd_collision, (1,))
    return wall_collision | crowd_collision


def _goal_flags(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    distance = jnp.linalg.norm(state.goal_pos - state.agent_pos, axis=-1)
    speed = jnp.linalg.norm(state.agent_vel, axis=-1)
    goal_radius = (
        config.agent_radius if config.mode == "multi" else config.agent_radius / 2.0
    )
    return (distance < goal_radius) & (speed < config.max_acc * config.dt)


def _social_penalty(distances: jax.Array, threshold: float, config: CrowdNavConfig):
    safe_distances = jnp.maximum(distances, 1e-6)
    penalties = 1.0 - jnp.exp(config.collision_coefficient / safe_distances)
    return penalties * (distances < threshold)


def _wall_reward(state: CrowdNavState, config: CrowdNavConfig) -> jax.Array:
    bounds = jnp.asarray(
        (config.width / 2.0, config.height / 2.0), dtype=_dtype(config)
    )
    distances = jnp.maximum(
        bounds - jnp.abs(state.agent_pos), config.agent_radius
    )
    if config.mode == "multi":
        # Legacy multi-agent reward applies the any-wall mask to both raw
        # penalties; unlike single-agent mode, it does not mask each component.
        safe_distances = jnp.maximum(distances, 1e-6)
        penalties = 1.0 - jnp.exp(
            config.collision_coefficient / safe_distances
        )
        close_to_any_wall = jnp.any(
            distances < 2.0 * config.agent_radius, axis=-1, keepdims=True
        )
        return jnp.sum(penalties * close_to_any_wall, axis=-1)
    penalties = _social_penalty(distances, 2.0 * config.agent_radius, config)
    return jnp.sum(penalties, axis=-1)


def _reward(state: CrowdNavState, config: CrowdNavConfig):
    distance = jnp.linalg.norm(state.goal_pos - state.agent_pos, axis=-1)
    old_distance = jnp.linalg.norm(
        state.goal_pos - state.last_agent_pos, axis=-1
    )
    distance_delta = old_distance - distance
    if config.mode == "multi":
        goal_reward = jnp.where(
            state.goal_reached,
            config.goal_reward,
            config.goal_distance_coefficient * distance_delta,
        )
    else:
        shaped_reward = (
            config.goal_distance_coefficient
            * jnp.sign(distance_delta)
            * distance_delta ** 2
        )
        goal_reward = jnp.where(
            state.goal_reached, config.goal_reward, shaped_reward
        )

    if config.mode == "multi":
        other_indices = _other_indices(config.n_agents)
        other_pos = state.agent_pos[other_indices]
        distances = jnp.linalg.norm(
            other_pos - state.agent_pos[:, None, :], axis=-1
        )
        social_threshold = 2.0 * config.agent_radius + 1.5
        social_reward = jnp.sum(
            _social_penalty(distances, social_threshold, config), axis=-1
        )
    else:
        distances = jnp.linalg.norm(
            state.crowd_pos - state.agent_pos[0], axis=-1
        )
        social_threshold = config.agent_radius + config.crowd_radius + 1.5
        social_reward = jnp.sum(
            _social_penalty(distances, social_threshold, config)
        )
        social_reward = jnp.reshape(social_reward, (1,))

    collision_reward = jnp.where(
        state.collided, config.collision_reward, social_reward
    )
    wall_reward = _wall_reward(state, config)
    total_reward = goal_reward + collision_reward + wall_reward
    info = {
        "goal": goal_reward,
        "collision": collision_reward,
        "wall": wall_reward,
    }
    if config.mode != "multi":
        total_reward = total_reward[0]
        info = {key: value[0] for key, value in info.items()}
    return total_reward, info


def _sample_multi_goals(key, config: CrowdNavConfig):
    key, subkey = jax.random.split(key)
    goal_keys = jax.random.split(subkey, config.n_agents)
    goals = jax.vmap(
        lambda goal_key: _uniform_goal_position(goal_key, config)
    )(goal_keys)
    return key, goals


def step_single(
    state: CrowdNavState, action: jax.Array, config: CrowdNavConfig
):
    """Advance one environment by one step.

    Returns ``(next_state, observation, reward, terminated, truncated, info)``.
    Rewards and observations are structured per agent in multi-agent mode.
    """
    key, step_key = jax.random.split(state.key)
    agent_pos, agent_vel = _update_controlled(state, action, config)

    if config.mode == "const":
        crowd_pos = state.crowd_pos + state.crowd_vel * config.dt
        crowd_vel = state.crowd_vel
    else:
        crowd_pos = state.crowd_pos
        crowd_vel = state.crowd_vel

    next_state = CrowdNavState(
        key=key,
        agent_pos=agent_pos,
        agent_vel=agent_vel,
        goal_pos=state.goal_pos,
        crowd_pos=crowd_pos,
        crowd_vel=crowd_vel,
        last_agent_pos=state.agent_pos,
        last_crowd_pos=state.crowd_pos,
        steps=state.steps + 1,
        goal_reached=state.goal_reached,
        collided=state.collided,
    )
    goal_reached = _goal_flags(next_state, config)
    collided = _collision_flags(next_state, config)
    next_state = next_state._replace(
        goal_reached=goal_reached, collided=collided
    )
    reward, info = _reward(next_state, config)

    if config.mode == "multi" and not config.one_goal:
        _, new_goals = _sample_multi_goals(step_key, config)
        goal_pos = jnp.where(
            goal_reached[:, None], new_goals, next_state.goal_pos
        )
        next_state = next_state._replace(goal_pos=goal_pos)

    if config.mode == "multi":
        terminated = jnp.any(collided)
        info["total_reward"] = jnp.sum(reward)
        info["terminal"] = collided
        info["goal_reached"] = goal_reached
        info["collided"] = collided
    else:
        terminated = collided[0] | goal_reached[0]
        info["total_reward"] = reward
        info["terminal"] = collided[0]
        info["goal_reached"] = goal_reached[0]
        info["collided"] = collided[0]
    truncated = (next_state.steps >= config.max_episode_steps) & ~terminated
    observation = _observe(next_state, config)

    if config.auto_reset:
        done = terminated | truncated

        def reset_branch(carry):
            final_state, final_observation, final_info = carry
            reset_state, reset_observation = reset_single(final_state.key, config)
            final_state = jax.tree_util.tree_map(
                lambda reset_value, final_value: jnp.where(
                    done, reset_value, final_value
                ),
                reset_state,
                final_state,
            )
            observation = jnp.where(done, reset_observation, final_observation)
            final_info = dict(final_info)
            final_info["final_observation"] = final_observation
            return final_state, observation, final_info

        def continue_branch(carry):
            final_state, final_observation, final_info = carry
            final_info = dict(final_info)
            final_info["final_observation"] = final_observation
            return final_state, final_observation, final_info

        next_state, observation, info = jax.lax.cond(
            done,
            reset_branch,
            continue_branch,
            (next_state, observation, info),
        )

    return next_state, observation, reward, terminated, truncated, info
