"""NDM Gym (Neural Dynamics Modeling Gym): learned differentiable dynamics models for
controlling physical agents.

Layers: ``core`` (math, kinematics, networks) -> ``robots`` -> ``motion`` -> ``sim`` -> ``tasks`` -> ``worldmodels``
-> ``policies`` -> ``algos`` (SuperTrack, SuperMimic) -> ``train`` / ``evaluate``.

A ``pip install`` of this repository installs the library, which needs PyTorch, NumPy and MuJoCo; the simulator (Isaac Lab 3 with
Newton and MuJoCo-Warp) and the data come from ``scripts/setup.sh``. Without the simulator, the simulator modules and
the commands that run it raise :class:`ndm_gym.sim.SimulatorNotInstalled`.
"""

__version__ = "0.2.0"


def make_world_model(algorithm: str, **kwargs):
    """Build an untrained G1 world model without loading a simulator or motion data.

    ``"supertrack"`` predicts accelerations and ``"supermimic"`` predicts state increments.
    Keyword arguments go to the model constructor, for example ``hidden=(256, 256)``.
    Call ``step(state, action, normalized_context)`` on the returned PyTorch module to predict the next state.
    """
    if algorithm == "supertrack":
        from .worldmodels.accel import AccelWorldModel

        return AccelWorldModel(**kwargs)
    if algorithm == "supermimic":
        from .worldmodels.increment import IncrementWorldModel

        return IncrementWorldModel(**kwargs)
    raise ValueError(f"Unknown G1 world model {algorithm!r}. Choose 'supertrack' or 'supermimic'.")
