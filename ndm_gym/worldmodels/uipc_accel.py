"""Options that make a training step of the ``libuipc`` world models faster (``docs/libuipc.md``), the same for every network, and the clocks for
a comparison at equal training time.

Every option is off by default, and a run without options takes the code path it always took, bit for bit. None changes the model, the data, the
random windows, the loss, the schedule or the evaluation (which stays eager and in fp32). What each removes from the step, and what it does to
the arithmetic:

- ``no_sync``: the host's waits for the device. The tokens the loss reads are looked up once, as an index, instead of by a boolean mask, whose
  size the host has to wait for at every use, and the normalizer's freeze test runs on the device. The same bits.
- ``fused_adamw``: AdamW's many passes over the parameters. 46 kernels (MLP) or 102 to 108 (RigidFormer) become 2 or 3. Equal up to float
  rounding.
- ``amp`` = "bf16": matrix products in 32 bits. Under autocast the network's products and attention run in bf16 (attention then has its flash
  kernel); the weights, the states, their integration and the loss stay in fp32.
- ``compile``: small kernels and their launches. torch.compile turns one step of the training rollout (batch lookup, features, network,
  integration, loss terms) and its backward pass into a few kernels, each doing many elementwise operations in one pass over the memory. Equal
  up to float rounding.
- ``cuda_graph``: the host's launches. The whole training step, from the batch lookup to AdamW, is recorded once as a CUDA graph and replayed
  with one call, so the device no longer waits for Python between kernels. AdamW then reads its learning rate and counts its steps on the
  device, in fp32 (``capturable``): equal up to float rounding.

An option that cannot be honoured raises (``StepOptions.check``, and torch.compile with ``fullgraph=True``, which raises on a graph break and when
its recompile limit is reached instead of running eagerly).

``compile`` and ``cuda_graph`` cost seconds once. ``warm_up`` spends them before the training clock starts and leaves no trace in the training, so
that both can be read: the training alone, and the training with its one-time seconds, which ``--empty-compile-cache`` keeps honest. ``ClockMarks``
evaluates a run at given times of its training clock, between its regular evaluations, which are a number of steps apart: how early the first one
comes, and how well a given time is met, would otherwise depend on the step's cost.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.nn as nn

from .rigidformer import Block

AMP = {"none": None, "bf16": torch.bfloat16}


def synced_clock(device: torch.device) -> float:
    """``time.perf_counter()`` once the device has finished its queued work (per-evaluation times)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@dataclass(frozen=True)
class StepOptions:
    """The options of one run (see the module's docstring); the trainers' flags of the same names. ``empty_compile_cache`` changes nothing, it
    demands: the run raises unless torch.compile starts from an empty cache."""

    no_sync: bool = False
    fused_adamw: bool = False
    amp: str = "none"
    compile: bool = False
    cuda_graph: bool = False
    empty_compile_cache: bool = False

    def check(self, device: torch.device) -> None:
        """Raise when the options cannot be honoured together or on ``device``."""
        if self.amp not in AMP:
            raise ValueError(f"--amp must be one of {tuple(AMP)}, got {self.amp!r}")
        if self.compile and not self.no_sync:
            raise ValueError("--compile needs --no-sync: a boolean mask has no static shape to compile")
        if self.cuda_graph and not self.no_sync:
            raise ValueError("--cuda-graph needs --no-sync: a CUDA graph cannot hold a wait of the host for the device")
        if self.cuda_graph and device.type != "cuda":
            raise ValueError(f"--cuda-graph needs a CUDA device, got {device}")
        if self.empty_compile_cache:
            cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
            if not (self.compile and cache and "TRITON_CACHE_DIR" not in os.environ) or (Path(cache).exists() and any(Path(cache).iterdir())):
                raise ValueError(
                    "--empty-compile-cache needs --compile, TORCHINDUCTOR_CACHE_DIR naming an empty or a new folder, and TRITON_CACHE_DIR unset "
                    f"(Triton's kernels then go below that folder); got {cache!r} and {os.environ.get('TRITON_CACHE_DIR')!r}"
                )

    @property
    def amp_dtype(self) -> torch.dtype | None:
        return AMP[self.amp]

    @property
    def prepare_steps(self) -> int:
        """The training steps that do one-time work (``warm_up``): compilation in the first, the CUDA graph's recording up to the last."""
        return GraphedStep.WARMUP + 2 if self.cuda_graph else int(self.compile)

    def record(self) -> dict:
        """The options that are not at their defaults, for a run's summary."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != f.default}


def add_step_arguments(ap: argparse.ArgumentParser) -> None:
    """The trainers' flags for ``StepOptions``, the same in every trainer."""
    g = ap.add_argument_group("faster training step (ndm_gym/worldmodels/uipc_accel.py; the same for every network, all off by default)")
    g.add_argument("--no-sync", action="store_true", help="No wait of the host for the device inside a training step (same bits).")
    g.add_argument("--fused-adamw", action="store_true", help="AdamW in one pass over the parameters (equal up to float rounding).")
    g.add_argument("--amp", choices=tuple(AMP), default="none", help="bf16: the network's products and attention in bf16, everything else in fp32.")
    g.add_argument("--compile", action="store_true", help="torch.compile of one rollout step with its loss terms (needs --no-sync).")
    g.add_argument("--cuda-graph", action="store_true", help="The whole training step replayed as one CUDA graph (needs --no-sync and CUDA).")
    g.add_argument("--empty-compile-cache", action="store_true", help="Stop unless --compile starts from an empty TORCHINDUCTOR_CACHE_DIR.")


def add_mark_arguments(ap: argparse.ArgumentParser) -> None:
    """The trainers' flags for ``ClockMarks``, the same in every trainer."""
    g = ap.add_argument_group("evaluations at given training times, outside every clock; they select and stop nothing (need --log-test-every-eval)")
    g.add_argument("--eval-at-seconds", type=float, nargs="+", default=[], metavar="S", help="When training has taken S seconds.")
    g.add_argument(
        "--eval-at-pair", type=Path, help="When it has taken as long as the finished run of the other network, given by its summary.json, had taken."
    )


def step_options(a: argparse.Namespace) -> StepOptions:
    """The parsed flags of ``add_step_arguments``."""
    return StepOptions(**{f.name: getattr(a, f.name) for f in fields(StepOptions)})


def run_net(net: nn.Module, amp: torch.dtype | None, *args: torch.Tensor) -> torch.Tensor:
    """``net(*args)``; with ``amp`` under autocast in that type, its output back in fp32. One autocast region per call, so that the weights are
    cast at every rollout step and their gradients add up over the rollout in fp32."""
    if amp is None:
        return net(*args)
    with torch.autocast(args[0].device.type, dtype=amp):
        y = net(*args)
    return y.float()


def compiled(fn: Callable, model: nn.Module) -> Callable:
    """``fn`` (one rollout step of ``model``) under torch.compile, static shapes, one graph or an error. A RigidFormer's rotary positions are
    switched to ``rope_rotate_fused``: the same values, which torch 2.11 compiles correctly when registers at zero positions are among the
    tokens (``rope_rotate`` it does not, see there)."""
    for m in model.modules():
        if isinstance(m, Block):
            m.fused_rope = True
    return torch.compile(fn, fullgraph=True, dynamic=False)


class HostCosine:
    """``CosineAnnealingLR`` in the host's doubles, as without options, written into the learning rate that a recorded step reads (a 0-dim
    tensor on the device; a Python number would be recorded once and never change)."""

    def __init__(self, lr_device: torch.Tensor, lr: float, steps: int) -> None:
        self.lr_device = lr_device
        self.host = torch.optim.SGD([torch.zeros(1)], lr=lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.host, T_max=max(steps, 1), eta_min=lr * 0.05)

    def step(self) -> None:
        self.host.step()  # holds no gradient, changes nothing: the scheduler expects an optimizer's step before its own
        self.sched.step()
        self.lr_device.fill_(self.host.param_groups[0]["lr"])


def make_optimizer(params: Iterable[nn.Parameter], lr: float, steps: int, opts: StepOptions, device: torch.device) -> tuple:
    """AdamW and its cosine schedule over ``steps``."""
    kw = {"fused": True} if opts.fused_adamw else {}
    if opts.cuda_graph:
        lr_device = torch.tensor(lr, dtype=torch.float32, device=device)
        return torch.optim.AdamW(params, lr=lr_device, weight_decay=1e-4, capturable=True, **kw), HostCosine(lr_device, lr, steps)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, **kw)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)


class GraphedStep:
    """``fn(*args) -> loss``, a whole training step, as one CUDA graph. The first call runs as it is (torch.compile compiles in it), the next
    ``WARMUP`` run on a side stream, the one after records the graph; from then on every call copies its arguments into the recorded ones and
    replays. Each call trains once and returns its own loss, detached: a loss that is still held keeps its step's autograd graph, whose
    gradient accumulators belong to the stream of that step, and the recording then fails."""

    WARMUP = 3

    def __init__(self, fn: Callable[..., torch.Tensor]) -> None:
        self.fn, self.calls, self.graph, self.args, self.loss = fn, 0, None, None, None
        self.side = torch.cuda.Stream()

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if self.calls == 1:
            return self.fn(*args).detach()
        if self.calls <= 1 + self.WARMUP:
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                loss = self.fn(*args).detach()
            torch.cuda.current_stream().wait_stream(self.side)
            return loss
        if self.graph is None:
            # cyclic garbage of torch.compile's traces can hold an earlier step's autograd graph, whose nodes belong to another stream
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.args = tuple(a.clone() for a in args)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = self.fn(*self.args).detach()
        for mine, new in zip(self.args, args, strict=True):
            mine.copy_(new)
        self.graph.replay()
        return self.loss.clone()


def warm_up(train_step: Callable[..., torch.Tensor], model: nn.Module, opt: torch.optim.Optimizer, steps: int, batch: int) -> None:
    """``steps`` (``StepOptions.prepare_steps``) calls of ``train_step`` that do its one-time work and leave no trace: they train on one window,
    the same ``batch`` times, and then the weights and the normalizer's statistics, AdamW's state and torch's random states are what they were.
    In place, because a recorded step keeps the addresses it was recorded with."""
    kept = {k: v.clone() for k, v in model.state_dict().items()}
    device = next(model.parameters()).device
    window = torch.zeros(batch, dtype=torch.long, device=device), torch.ones(batch, dtype=torch.long, device=device)
    model.train()
    with torch.random.fork_rng([device] if device.type == "cuda" else []):
        for _ in range(steps):
            train_step(*window)
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(kept[k])
        for s in opt.state.values():
            for v in s.values():
                v.zero_()  # as AdamW creates them in its first step


def read_pair(path: Path, net: str, same: dict, opts: StepOptions) -> tuple[float, float]:
    """The seconds of training after which the run with the summary ``path`` had stopped, and its one-time seconds. It must be the other
    network's, with the values of ``same`` and with the same options."""
    s = json.loads(path.read_text(encoding="utf-8"))
    want = same | {"step_options": opts.record()}
    got = {k: s.get(k) for k in same} | {"step_options": s.get("step_options", {})}
    if s["net"] == net or got != want:
        raise ValueError(f"--eval-at-pair {path}: not the run of the network other than {net!r} with {want}, but {s['net']!r} with {got}")
    return s["history"][-1]["train_s"], s["one_time"]["seconds"] if opts.prepare_steps else 0.0


class ClockMarks:
    """Evaluations of a run at given times of its training clock (``train_s``), besides its regular ones. They are outside every clock, and
    neither the selection of the best weights nor the stopping rule sees them.

    ``marks``, one dict each: ``at``, the time of the reading, a budget or what the paired run had taken when it stopped (``of``); ``one_time``,
    whether the run's own one-time seconds are part of that time (without one-time work there is one reading, without them); ``clock``, where
    this lies on the run's training clock. Once reached, ``step``, ``train_s`` and the ``val`` and ``test`` metrics at that point are added. A mark
    stays without them when the run stops earlier, or when its ``clock`` is not above zero: the one-time work alone then takes longer."""

    def __init__(self, budgets: Iterable[float], pair: tuple[float, float] | None, one_time_s: float, device: torch.device) -> None:
        times = [("budget", b, b) for b in budgets] + ([("pair", pair[0], pair[0] + pair[1])] if pair else [])
        self.marks = []
        for of, alone, whole in times:
            self.marks.append({"of": of, "at": round(alone, 3), "one_time": False, "clock": round(alone, 3)})
            if one_time_s:
                self.marks.append({"of": of, "at": round(whole, 3), "one_time": True, "clock": round(whole - one_time_s, 3)})
        self.left = sorted((m for m in self.marks if m["clock"] > 0), key=lambda m: m["clock"])
        self.device, self.last = device, None
        self.seconds = 0.0  # spent in these evaluations so far

    def after_step(self, step: int, zero: float, evaluate: Callable[[], dict]) -> None:
        """Evaluate if ``step``, just launched, is the first to end at or after a mark. ``zero``: when the training clock started, moved by the
        regular evaluations since. The host reads the clock when the step before has ended and adds the mean step: it stays at most one step ahead
        of the device, which always has its next step waiting, as in a run without marks."""
        if not self.left:
            return
        zero += self.seconds
        ahead = 1.0
        if self.device.type == "cuda":
            last, self.last = self.last, torch.cuda.Event()
            self.last.record()
            if last is None:
                return
            last.synchronize()
            ahead = step / (step - 1)
        now = (time.perf_counter() - zero) * ahead
        if now < self.left[0]["clock"]:
            return
        t = synced_clock(self.device)
        now = max(now, t - zero)
        found = {"step": step, "train_s": round(t - zero, 3), **evaluate()}
        while self.left and self.left[0]["clock"] <= now:
            self.left.pop(0).update(found)
        self.seconds += synced_clock(self.device) - t

    def record(self) -> dict:
        """For the run's summary."""
        return {"seconds": round(self.seconds, 3), "marks": self.marks}
