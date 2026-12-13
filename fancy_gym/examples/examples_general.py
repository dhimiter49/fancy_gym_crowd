from collections import defaultdict

import gymnasium as gym
from matplotlib import pyplot as plt
import numpy as np

import fancy_gym
from fancy_gym.envs.classic_control.crowd_navigation.mp_multi_agent_vec_env import (
    make_mp_multi_agent_vec_env
)
from fancy_gym.envs.classic_control.crowd_navigation.multi_agent_vec_env import (
    make_multi_agent_vec_env
)

def plot_rewards(rewards: list):
    cumulative_rewards = [sum(rewards[:i+1]) for i in range(len(rewards))]
    fig, axs = plt.subplots(2, 1, figsize=(10, 5))

    axs[0].plot(cumulative_rewards)
    axs[0].set_title('Cumulative Rewards')
    axs[0].set_xlabel('Step')
    axs[0].set_ylabel('Cumulative Reward')

    axs[1].plot(rewards)
    axs[1].set_title('Reward per Step')
    axs[1].set_xlabel('Step')
    axs[1].set_ylabel('Reward')

    plt.tight_layout()
    plt.show()

def example_general(env_id="Pendulum-v1", seed=1, iterations=1000, render=True, plot=False, condition=False):
    """
    Example for running any env in the step based setting.
    This also includes DMC environments when leveraging our custom make_env function.

    Args:
        env_id: OpenAI/Custom gym task id or either `domain_name-task_name` or `manipulation-environment_name` for DMC tasks
        seed: seed for deterministic behaviour
        iterations: Number of rollout steps to run
        render: Render the episode

    Returns:

    """

    env = gym.make(env_id)
    rewards = 0
    obs = env.reset(seed=seed)
    print("Observation shape: ", env.observation_space.shape)
    print("Action shape: ", env.action_space.shape)


    for i in range(iterations):
        action = env.action_space.sample()

        if condition:
            import torch
            action = (torch.from_numpy(action), torch.diag(torch.ones(action.shape)) * 0.1)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards += reward
        if render:
            env.render()

        if terminated or truncated:
            print(rewards)
            if plot:
                plot_rewards(rewards)
            rewards = 0
            obs = env.reset()

def example_async(env_id="fancy/HoleReacher-v0", n_cpu=4, seed=int('533D', 16), n_samples=800):
    """
    Example for running any env in a vectorized multiprocessing setting to generate more samples faster.
    This also includes DMC and DMP environments when leveraging our custom make_env function.
    Be aware, increasing the number of environments reduces the total length of the individual episodes.

    Args:
        env_id: OpenAI/Custom gym task id or either `domain_name-task_name` or `manipulation-environment_name` for DMC tasks
        seed: seed for deterministic behaviour
        n_cpu: Number of cpus cores to use in parallel
        n_samples: number of samples generated in total by all environments.

    Returns: Tuple of (obs, reward, done, info) with type np.ndarray

    """
    env = gym.vector.AsyncVectorEnv([fancy_gym.make_rank(env_id, seed, i) for i in range(n_cpu)])
    # OR
    # envs = gym.vector.AsyncVectorEnv([make_env(env_id, seed + i) for i in range(n_cpu)])

    # for plotting
    rewards = np.zeros(n_cpu)
    buffer = defaultdict(list)

    obs = env.reset()

    # this would generate more samples than requested if n_samples % num_envs != 0
    repeat = int(np.ceil(n_samples / env.num_envs))
    for i in range(repeat):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        buffer['obs'].append(obs)
        buffer['reward'].append(reward)
        buffer['terminated'].append(terminated)
        buffer['truncated'].append(truncated)
        buffer['info'].append(info)
        rewards += reward

        done = terminated or truncated
        if np.any(done):
            print(f"Reward at iteration {i}: {rewards[done]}")
            rewards[done] = 0

    # do not return values above threshold
    return *map(lambda v: np.stack(v)[:n_samples], buffer.values()),

def example_general_mp_multi(
    env_id="fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0",
    seed=10,
    iterations=2000,
    render=True,
    plot=False,
    n_policy_crowd=3,
):
    """
    Example for running a movement primitive environment whose world contains several
    agents that are all driven by the same policy.

    The action of the policy are movement primitive parameters, not raw actions, and
    one world step advances *all* controlled agents at once. Therefore the single
    agent black box (``gym.make(env_id)``) can not be used here: it would only apply
    the parameters to the ego agent and leave the crowd untouched. Use
    ``make_mp_multi_agent_vec_env`` instead, it exposes the agents of the world as the
    sample sources of a vectorised environment and decodes the movement primitive
    parameters of every agent with its own movement primitive instance.

    Args:
        env_id: id of a movement primitive variant of a multi agent crowd navigation
            environment, e.g. ``fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0``
        seed: seed for deterministic behaviour
        iterations: Number of world steps to run
        render: Render the episode
        plot: plot the returns of one agent at the end
        n_policy_crowd: number of crowd members that are driven by the policy in
            addition to the ego agent

    Returns:

    """
    venv = make_mp_multi_agent_vec_env(
        env_id,
        seed=seed,
        n_policy_crowd=n_policy_crowd,
        agent_reset_mode="immediate",
    )
    print("Agents in the world: ", venv.num_envs,
          f"(1 ego agent + {n_policy_crowd} policy driven crowd members)")
    print("Observation shape: ", venv.observation_space.shape)
    print("Action shape: ", venv.action_space.shape, "(movement primitive parameters)")

    # the vector env returns one observation row per agent of the world
    obs = venv.reset()
    assert obs.shape == (venv.num_envs,) + venv.observation_space.shape

    returns = np.zeros(venv.num_envs)
    history = []
    for i in range(iterations):
        # one action per controlled agent, in movement primitive parameter space
        action = np.stack([venv.action_space.sample() for _ in range(venv.num_envs)])

        obs, reward, done, info = venv.step(action)
        returns += reward
        history.append(returns.copy())
        if render:
            venv.render()

        # every agent runs its own sub-episode, done therefore is an array
        for agent in np.flatnonzero(done):
            print(f"agent {agent}: sub-episode of {info[agent]['episode']['l']} steps "
                  f"finished, return {returns[agent]:.2f}, "
                  f"success {info[agent]['is_success']}")
            returns[agent] = 0
            if plot:
                plot_rewards(list(np.stack(history)[:, agent]))
                history = []

    venv.close()


def example_multi_agent_step_based(
    env_id="fancy/CrowdNavigationORCAMultiLiDARVel-v0",
    seed=10,
    iterations=2000,
    render=True,
    n_policy_crowd=3,
):
    """
    Example for running the step based version of a world with several agents that
    are all driven by the same policy.

    The world owns the agents, so ``gym.make(env_id)`` is not used here: its ``step``
    only controls the ego agent. ``make_multi_agent_vec_env`` exposes every controlled
    agent as a sample source, the action is a raw velocity command per agent.

    Args:
        env_id: id of a step based multi agent crowd navigation environment
        seed: seed for deterministic behaviour
        iterations: Number of world steps to run
        render: Render the episode
        n_policy_crowd: number of crowd members that are driven by the policy in
            addition to the ego agent

    Returns:

    """
    venv = make_multi_agent_vec_env(
        env_id, seed=seed, n_policy_crowd=n_policy_crowd, agent_reset_mode="immediate"
    )
    print("Agents in the world: ", venv.num_envs,
          f"(1 ego agent + {n_policy_crowd} policy driven crowd members)")
    print("Observation shape: ", venv.observation_space.shape)
    print("Action shape: ", venv.action_space.shape, "(raw velocity command)")

    obs = venv.reset()
    returns = np.zeros(venv.num_envs)
    for i in range(iterations):
        action = np.stack([venv.action_space.sample() for _ in range(venv.num_envs)])

        obs, reward, done, info = venv.step(action)
        returns += reward
        if render:
            venv.render()

        for agent in np.flatnonzero(done):
            print(f"agent {agent}: sub-episode of {info[agent]['episode']['l']} steps "
                  f"finished, return {returns[agent]:.2f}, "
                  f"success {info[agent]['is_success']}")
            returns[agent] = 0

    venv.close()


def main(render=True):
    # Basic gym task
    # example_general("Pendulum-v1", seed=10, iterations=2000, render=render, plot=False)

    # Step based crowd navigation, the policy drives the ego agent and the crowd
    # example_multi_agent_step_based("fancy/CrowdNavigationORCAMultiLiDARVel-v0", seed=10,
                                   # iterations=2000, render=render, n_policy_crowd=3)

    # Movement primitive variant, the policy drives the ego agent and the crowd
    example_general_mp_multi("fancy_ProDMP/CrowdNavigationORCAMultiLiDARVel-v0", seed=10,
                             iterations=2000, render=render, plot=False, n_policy_crowd=3)

    # Vectorized multiprocessing environments
    # example_async(env_id="HoleReacher-v0", n_cpu=2, seed=int('533D', 16), n_samples=2 * 200)

if __name__ == '__main__':
    main()