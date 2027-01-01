"""World model of one or two hands and the object they handle, on the hand-object state (tasks.hand_tracking), in the two
parameterizations of the LAFAN1 world models. ``increment`` (SuperMimic's, worldmodels.increment): an MLP predicts the
increments of every state component. ``accel`` (SuperTrack's, worldmodels.accel): it predicts the accelerations of the
joints and of the object (linear and angular, world frame), integrated with semi-implicit Euler over one control step.
Both read the hands' joints, the object about each palm and in the world (its height and tilt decide the contact with the
floor), and the position targets' offsets from the joints, and both are fit with the same error: the next state's, in
units of the spread of one true step's increments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ..core.nets import ACTIVATIONS, mlp, run_mlp
from ..core.normalizer import RunningNorm
from ..core.rotations import mat_to_6d, so3_exp, so3_log
from ..state import CONTROL_DT

if TYPE_CHECKING:
    from collections.abc import Sequence

KINDS = ("increment", "accel")
# the hand-object state tuple S = (q, qd, p, R, v, w) of tasks.hand_tracking: the hands' joint positions and velocities
# (..., num_joints), the object's position (..., 3), rotation matrix (..., 3, 3), world linear and angular velocity (..., 3)
HandState = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class HandWorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, u_t), u_t the joints' position targets."""

    def __init__(self, num_joints: int, palm_translations: Sequence[int] = (0, 1, 2), palm_keypoints: Sequence[int] = (0,),
                 hidden: Sequence[int] = (1024, 1024, 1024), act: str = "silu", layer_norm: bool = True, kind: str = "increment") -> None:  # fmt: skip
        """``palm_translations``: the columns of the palms' slides; ``palm_keypoints``: the palms among the keypoints
        (HandKinematics' of the same names)."""
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind, self.num_joints = kind, num_joints
        self.palm_keypoints = list(palm_keypoints)
        # the palms' translations are left out of the input: the dynamics do not depend on them
        posed = [j for j in range(num_joints) if j not in set(palm_translations)]
        self.slides = len(palm_translations)  # one hand's: 3 with a floating palm, 0 on an arm
        if len(self.palm_keypoints) == 1 and posed != list(range(self.slides, num_joints)):
            raise ValueError(f"one hand's palm slides must be its first columns, got {list(palm_translations)}")
        if len(self.palm_keypoints) > 1:  # one hand reads a plain slice (``inputs``): no buffer more for --layout to copy
            self.register_buffer("posed", torch.tensor(posed), persistent=False)
        inp = len(posed) + num_joints + len(self.palm_keypoints) * (3 + 6) + 3 + 3 + 1 + 6 + num_joints
        increments = num_joints + num_joints + 3 + 3 + 3 + 3
        out = increments if kind == "increment" else num_joints + 3 + 3  # or the joints' and the object's accelerations
        self.net = mlp(inp, list(hidden), out, act=ACTIVATIONS[act], layer_norm=layer_norm)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(inp)
        self.out_norm = RunningNorm(out, eps=1e-4 if kind == "increment" else 1e-4 / CONTROL_DT)
        # accel: the spread of one true step's increments, the error's units (increment: the output normalizer's)
        self.err_norm = RunningNorm(increments, eps=1e-4) if kind == "accel" else None
        # floors on the error normalization: joint positions and velocities, the object's position, rotation, velocities
        self.register_buffer("err_floor", torch.cat((torch.full((num_joints,), 1e-3), torch.full((num_joints,), 2e-2), torch.full((3,), 5e-4),
                                                     torch.full((3,), 5e-3), torch.full((3,), 1e-2), torch.full((3,), 5e-2))))  # fmt: skip

    def inputs(self, S: HandState, fk: tuple[torch.Tensor, torch.Tensor], u: torch.Tensor) -> torch.Tensor:
        q, qd, p, R, v, w = S
        keypoints, palm_R = fk
        if len(self.palm_keypoints) == 1:
            Rt = palm_R.transpose(-1, -2)
            return torch.cat((q[..., self.slides :], qd, (Rt @ (p - keypoints[..., 0, :]).unsqueeze(-1)).squeeze(-1), mat_to_6d(Rt @ R), v, w, p[..., 2:3],
                              mat_to_6d(R), u - q), -1)  # fmt: skip
        palms_alone = keypoints.shape[-2] == len(self.palm_keypoints)  # HandKinematics.palm's keypoints, not forward's
        about = []  # the object about each palm, in the palm's frame
        for hand, k in enumerate(range(len(self.palm_keypoints)) if palms_alone else self.palm_keypoints):
            Rt = palm_R[..., hand, :, :].transpose(-1, -2)
            about += [(Rt @ (p - keypoints[..., k, :]).unsqueeze(-1)).squeeze(-1), mat_to_6d(Rt @ R)]
        return torch.cat((q[..., self.posed], qd, *about, v, w, p[..., 2:3], mat_to_6d(R), u - q), -1)

    @staticmethod
    def increments(S: HandState, S1: HandState) -> torch.Tensor:
        """The increments from S to S1: the object's rotation in its own frame."""
        q, qd, p, R, v, w = S
        q1, qd1, p1, R1, v1, w1 = S1
        return torch.cat((q1 - q, qd1 - qd, p1 - p, so3_log(R.transpose(-1, -2) @ R1), v1 - v, w1 - w), -1)

    def targets(self, S: HandState, S1: HandState) -> torch.Tensor:
        """The regression targets, what ``out_norm`` normalizes: the increments from S to S1, or (accel) the mean
        accelerations over the step of the joints and of the object."""
        if self.kind == "increment":
            return self.increments(S, S1)
        return torch.cat((S1[1] - S[1], S1[4] - S[4], S1[5] - S[5]), -1) / CONTROL_DT

    def step(self, S: HandState, fk: tuple[torch.Tensor, torch.Tensor], u: torch.Tensor) -> HandState:
        """The next state from ``S``, its forward kinematics ``fk`` (HandKinematics.forward, or its ``palm``: only the
        palms' poses are read) and the targets ``u``."""
        q, qd, p, R, v, w = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, fk, u)))
        d = y * self.out_norm.std() + self.out_norm.mean
        if self.kind == "accel":  # semi-implicit Euler over the control step; the angular velocity is the world frame's
            aq, av, aw = d.split((self.num_joints, 3, 3), -1)
            qd1, v1, w1 = qd + CONTROL_DT * aq, v + CONTROL_DT * av, w + CONTROL_DT * aw
            return q + CONTROL_DT * qd1, qd1, p + CONTROL_DT * v1, so3_exp(CONTROL_DT * w1) @ R, v1, w1
        dq, dqd, dp, dth, dv, dw = d.split((self.num_joints, self.num_joints, 3, 3, 3, 3), -1)
        return q + dq, qd + dqd, p + dp, R @ so3_exp(dth), v + dv, w + dw

    def error(self, S_hat: HandState, S: HandState) -> torch.Tensor:
        """The prediction's error in the increments' layout, in units of the increments' spread."""
        q, qd, p, R, v, w = S
        qh, qdh, ph, Rh, vh, wh = S_hat
        e = torch.cat((qh - q, qdh - qd, ph - p, so3_log(R.transpose(-1, -2) @ Rh), vh - v, wh - w), -1)
        std = self.out_norm.std() if self.kind == "increment" else self.err_norm.std()
        return e / torch.maximum(std, self.err_floor)
