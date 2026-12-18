# Batched JAX crowd navigation

`crowd_nav_jax` is a separate, optional backend for the const, static, and
multi-agent crowd-navigation tasks. It does not replace or import the existing
NumPy environments, so installing JAX is only necessary when importing this
package directly.

## Installation in `trp`

`trp` uses Python 3.9, so the commands below pin JAX 0.4.30 rather than
installing a newer release that may require a newer Python version.

```bash
conda activate trp

# CPU-only
python -m pip install "jax[cpu]==0.4.30"
```

For CUDA 12, use this instead of the CPU command:

```bash
python -m pip install "jax[cuda12]==0.4.30"
```

If your other NVIDIA packages are from CUDA 12.4, this alternative keeps the
additionally installed NVCC package in the 12.4 series as well:

```bash
python -m pip install "jax[cuda12]==0.4.30" "nvidia-cuda-nvcc-cu12==12.4.131"
```

Inspect the dependency plan before installing into an environment shared with
PyTorch or TensorFlow:

```bash
python -m pip install --dry-run "jax[cuda12]==0.4.30"
```

Verify the installation:

```bash
python -c "import jax; print(jax.__version__); print(jax.devices())"
```

A CUDA installation should list a `cuda(...)` device.

## Quick start

```python
import jax
import jax.numpy as jnp

from fancy_gym.envs.classic_control.crowd_nav_jax import CrowdNavJax

# Optional: select the GPU explicitly.
device = jax.devices("gpu")[0]

env = CrowdNavJax.const(
    n_crowd=6,
    num_envs=128,
    velocity_control=True,
    device=device,
)
state, obs = env.reset(seed=0)

# obs: [128, 32]; actions: [128, 2]
actions = jnp.zeros(env.action_shape, dtype=obs.dtype)
state, obs, reward, terminated, truncated, info = env.step(state, actions)
# reward/terminated/truncated: [128]
```

The other constructors are:

```python
static_env = CrowdNavJax.static(n_crowd=4, num_envs=128)
multi_env = CrowdNavJax.multi_agent(n_agents=6, num_envs=64)
```

For `multi_env`, actions have shape `[64, 6, 2]`, observations have shape
`[64, 6, 28]`, and rewards have shape `[64, 6]`. Termination and truncation
are per environment (`[64]`), and `info["total_reward"]` contains the sum over
agents. An episode terminates if any agent collides, matching the legacy
inter-crowd task.

## Gymnasium and movement primitives

When JAX is installed, importing `fancy_gym` also registers these raw
Gymnasium IDs:

- `fancy/CrowdNavigationJaxConst-v0`
- `fancy/CrowdNavigationJaxConstVel-v0`
- `fancy/CrowdNavigationJaxStatic-v0`
- `fancy/CrowdNavigationJaxStaticVel-v0`
- `fancy/CrowdNavigationJaxInter-v0`
- `fancy/CrowdNavigationJaxInterVel-v0`

Each has corresponding `fancy_ProMP/...` and `fancy_DMP/...` IDs. For example:

```python
import gymnasium as gym

env = gym.make("fancy_ProMP/CrowdNavigationJaxConst-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(
    env.action_space.sample()
)
```

`CrowdNavJaxEnv` is the single-environment Gymnasium adapter used by these
registrations. MP_PyTorch remains entirely in NumPy/PyTorch on the host. The
adapter converts each action to JAX, advances one device-resident state, and
returns NumPy observations, rewards, done flags, and info values. Multi-agent
actions, observations, positions, and velocities are flattened in agent-major
order so their dimensions match the trajectory generator. Observation bounds
are finite and conservative; const-crowd bounds include maximum episode drift.

The `Vel` registrations intentionally use desired-velocity tracking for
ProMP/DMP. Legacy `Vel` wrappers fall back to PD acceleration control for those
MP types, which does not match their velocity-controlled environment. The JAX
behavior is therefore a deliberate correction, not bit-for-bit legacy MP
equivalence.

`max_episode_steps` is fixed at registration because it also determines the
reward coefficients. Overriding only Gymnasium's outer `TimeLimit` can make the
two horizons inconsistent; construct a custom `CrowdNavJaxEnv` configuration
when a different horizon is needed.

**ProDMP is not registered.** The repository's custom MPC constructor currently
fails for the legacy crowd environments as well (`MPCLinear` rejects the
`relax_uncertainty` argument). Multi-agent ProDMP would additionally require a
per-agent MPC interface rather than the current single-agent goal/wall/crowd
interface. This is independent of JAX.

MP execution is synchronous and repeatedly crosses the host/device boundary;
it does not provide batched GPU training performance. Use `CrowdNavJax`
directly for parallel device-resident rollouts. Registrations are skipped when
JAX is unavailable, so existing NumPy-only `fancy_gym` imports remain valid.

## Reset behavior

`auto_reset=True` is the default. After a terminal or time-limit transition,
`step` returns the transition's reward and done flags but resets the returned
state for the next call. The pre-reset observation is available as
`info["final_observation"]`; the returned observation belongs to the fresh
state. With a fixed JIT signature, `final_observation` is present on every
auto-reset step, including unfinished ones; use `terminated | truncated` to
identify actual episode boundaries.

Reset uses bounded rejection sampling (`max_reset_attempts=100` by default).
The candidate with the best constraint-clearance score is returned if the cap
is reached, preventing an unsatisfiable configuration from deadlocking a
batch. Configurations that cannot possibly fit the requested goal/crowd
clearances are rejected upfront. For pathological combinations that pass
those checks but cannot satisfy every constraint simultaneously, strict
clearance is not guaranteed at the attempt cap; use a larger arena or fewer
crowd members when strict spacing is required.

With `auto_reset=False`, selectively reset finished environments with:

```python
state, obs = env.reset_done(state, terminated | truncated)
```

Unfinished states are preserved and their observations are recomputed.

## Supported scope

| Feature | Const | Static | Multi-agent |
|---|---:|---:|---:|
| Policy-controlled agents | 1 | 1 | `n_agents` |
| Uncontrolled crowd | Constant velocity | Stationary | None |
| Cartesian acceleration control | Yes | Yes | Yes |
| Cartesian velocity control | Yes | Yes | Yes |
| Standard observations | Yes | Yes | Yes |
| Sequence observations | Yes | Yes | Yes |
| Continuous collision checking | Yes | Yes | Yes |
| Legacy-shaped rewards | Yes | Yes | Per agent |
| Goal respawning | No | No | Optional |
| Seeded batch reset | Yes | Yes | Yes |
| Automatic/selective reset | Yes | Yes | Yes |

Not implemented in this version: ORCA, SFM, planned non-constant crowd motion,
LiDAR, polar observations/actions, variable radii, observation noise, one-way
spawn mode, pickle test cases, rendering, and ProDMP/MPC registration.

The multi-agent API deliberately uses structured per-agent arrays instead of
the legacy flattened action/observation vectors. Reset distributions are not
bit-for-bit identical to NumPy: among other differences, legacy non-one-way
const mode centers the agent while JAX samples it uniformly, and PRNG sequence,
interceptor rotation, and attempt counting differ.

Fixed-state step dynamics, observations, and rewards are parity-tested against
the working legacy paths, including near-wall multi-agent rewards. Strict goal
speed/distance comparisons exactly at a boundary can still differ in float32,
especially with saturating actions; use float64 for boundary-sensitive parity
checks. The legacy multi-agent `sequence_obs=True` path raises a NumPy
concatenation error; the JAX sequence layout is tested independently.

## Devices and performance

- `jax.vmap` batches independent environments and `jax.jit` compiles reset and
  step. Configurations and array shapes are static; changing them triggers a
  new compilation.
- Keep states and actions on the device across training steps. Converting to
  NumPy every step introduces host synchronization and transfer overhead.
- The first call includes compilation time. Small batches may run faster on
  CPU; benchmark the intended batch and crowd sizes on the target GPU.
- Float32 is the default. Float64 requires
  `jax.config.update("jax_enable_x64", True)` before creating arrays and
  `CrowdNavConfig(dtype="float64")`.

## Tests

```bash
# Force CPU
JAX_PLATFORMS=cpu python -m pytest -q test/test_crowd_nav_jax.py test/test_crowd_nav_jax_mp.py

# Use JAX's default backend (CUDA when installed and available)
python -m pytest -q test/test_crowd_nav_jax.py test/test_crowd_nav_jax_mp.py

# Repository generic full-episode and determinism tests for the new MP IDs
python -m pytest -q test/test_fancy_envs.py -k CrowdNavigationJax
```

The suite covers batching, seeded resets, single-versus-`vmap` equivalence,
acceleration and velocity limits, crowd updates, continuous collisions, goal
and time-limit handling, auto/selective reset, bounded reset fallback,
multi-agent collisions and goal respawning, float64 boundary behavior,
fixed-state NumPy reference parity, Gymnasium adapter equivalence, and real
ProMP/DMP construction and rollouts.
