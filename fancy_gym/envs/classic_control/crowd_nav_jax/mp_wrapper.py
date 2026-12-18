"""ProMP/DMP wrappers for the Gymnasium JAX crowd adapter.

ProDMP is not registered: the repository's custom MPC construction currently
fails for legacy crowd environments too, and multi-agent MPC additionally
needs a per-agent interface rather than the current single-agent state.
"""

from copy import deepcopy

from fancy_gym.envs.classic_control.crowd_navigation.mp_wrapper import (
    MPWrapper_Crowd,
)
from fancy_gym.envs.classic_control.crowd_navigation.mp_wrapper_static import (
    MPWrapper_CrowdStatic,
)


def _promp_dmp_config(mp_config):
    return {
        mp_type: deepcopy(mp_config[mp_type])
        for mp_type in ("ProMP", "DMP")
    }


def _velocity_mp_config(mp_config):
    """Use desired-velocity tracking for ProMP/DMP, not acceleration PD.

    This intentionally fixes the legacy Vel-wrapper mismatch where ProMP/DMP
    fell back to a PD acceleration controller for a velocity-controlled env.
    """
    config = deepcopy(mp_config)
    for mp_type in ("ProMP", "DMP"):
        if mp_type in config:
            config[mp_type]["controller_kwargs"] = {
                "controller_type": "velocity"
            }
    return config


class MPWrapper_CrowdJax(MPWrapper_Crowd):
    """Acceleration-controlled const-crowd ProMP/DMP interface."""

    mp_config = _promp_dmp_config(MPWrapper_Crowd.mp_config)


class MPWrapper_CrowdJax_Vel(MPWrapper_CrowdJax):
    """Velocity-controlled const-crowd ProMP/DMP interface."""

    mp_config = _velocity_mp_config(MPWrapper_CrowdJax.mp_config)


class MPWrapper_CrowdJaxStatic(MPWrapper_CrowdStatic):
    """Acceleration-controlled static-obstacle ProMP/DMP interface."""

    mp_config = _promp_dmp_config(MPWrapper_CrowdStatic.mp_config)


class MPWrapper_CrowdJaxStatic_Vel(MPWrapper_CrowdJaxStatic):
    """Velocity-controlled static-obstacle ProMP/DMP interface."""

    mp_config = _velocity_mp_config(MPWrapper_CrowdJaxStatic.mp_config)


class MPWrapper_CrowdJaxMulti(MPWrapper_CrowdJax):
    """Multi-agent ProMP/DMP interface with flattened agent state.

    ProDMP is intentionally not registered for multi-agent mode: the current
    MPC controller consumes one agent's goal, wall distances, and neighboring
    crowd rather than a flattened multi-agent control state.
    """

    mp_config = _promp_dmp_config(MPWrapper_Crowd.mp_config)


class MPWrapper_CrowdJaxMulti_Vel(MPWrapper_CrowdJaxMulti):
    """Velocity-controlled multi-agent ProMP/DMP interface."""

    mp_config = _velocity_mp_config(MPWrapper_CrowdJaxMulti.mp_config)


__all__ = [
    "MPWrapper_CrowdJax",
    "MPWrapper_CrowdJax_Vel",
    "MPWrapper_CrowdJaxStatic",
    "MPWrapper_CrowdJaxStatic_Vel",
    "MPWrapper_CrowdJaxMulti",
    "MPWrapper_CrowdJaxMulti_Vel",
]
