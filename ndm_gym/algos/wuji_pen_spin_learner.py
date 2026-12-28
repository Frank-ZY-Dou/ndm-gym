"""PenSpin training schedules and open-loop world model updates on NDM Gym replay."""

import json
import math
from dataclasses import dataclass

import torch

from ..buffer import ReplayBuffer
from ..core.normalizer import RunningNorm
from ..sim.wuji_pen_spin import collect
from ..tasks.wuji_pen_spin import motion_tables
from .common import lr_at


@dataclass(frozen=True)
class Budget:
    worlds: int = 2048
    rounds: int = 8000
    warmup: int = 64
    wm_only: int = 500
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_window: int = 8
    wm_hidden: tuple = (2048, 2048, 2048)
    buffer_steps: int = 1000
    holdout_fraction: float = 0.1
    failure_frac: float = 0.25
    failure_horizon: int = 16
    action_noise: float = 0.1
    pi_batch: int = 1024
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    lr: float = 2e-4

    def steps(self, k):
        """Cumulative simulator steps per world after k iterations, UTD 0.4."""
        return self.warmup + 5 * k // 2

    def rate(self, iteration):
        return self.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * iteration / 250000)))


@dataclass(frozen=True)
class TrackBudget(Budget):
    variant: str = "st1"
    rounds: int = 20000
    warmup: int = 32
    wm_only: int = 300
    wm_batches: int = 4
    pi_batch: int = 4096
    horizon: int = 16
    lr: float = 4e-4
    decay: int = 20000
    imag_noise: float = 0.2
    wm_objective: str = "accel-squared-v2"

    def steps(self, k):
        return self.warmup + k

    def rate(self, iteration):
        # The loop counts from zero and the Adroit learning rate schedule starts at one.
        return lr_at(iteration + 1, self.lr, self.decay)


@dataclass(frozen=True)
class FutureTrack(TrackBudget):
    variant: str = "future5"
    lookahead: int = 5


@dataclass(frozen=True)
class FutureMimic(Budget):
    variant: str = "future5"
    lookahead: int = 5


def wm_window(batch):
    # Include the physical successor of each terminal state, then mask the
    # remainder. The next row in replay can already be a different grasp.
    def states(key):
        return torch.cat((batch[key][:, :1], batch[key + "1"]), 1).transpose(0, 1)

    return states("q"), states("v"), batch["ctrl"].transpose(0, 1), batch["mask"].bool().T


class WorldUpdate:
    """Capture just the fixed-shape WM forward/backward. Adam keeps a live LR."""

    def __init__(self, agent, graphs=True):
        self.agent = agent
        self.stream = torch.cuda.Stream() if graphs else None
        self.graph = None
        self.warmup = 3

    def backward(self, window):
        self.agent.opt_wm.zero_grad(set_to_none=True)
        loss = self.agent.wm_loss(*window)
        loss.backward()
        return loss.detach()

    def __call__(self, window):
        if self.stream is None:
            loss = self.backward(window)
        elif self.warmup:
            self.warmup -= 1
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                loss = self.backward(window)
            torch.cuda.current_stream().wait_stream(self.stream)
        else:
            if self.graph is None:
                self.static = tuple(x.clone() for x in window)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.loss = self.backward(self.static)
            else:
                for dest, src in zip(self.static, window):
                    dest.copy_(src)
            self.graph.replay()
            loss = self.loss.clone()
        torch.nn.utils.clip_grad_norm_(self.agent.wm.parameters(), 1.0, error_if_nonfinite=True)
        self.agent.opt_wm.step()
        return loss


class PenReplay(ReplayBuffer):
    """Sample chronological model windows without mixing training and held-out worlds.

    A start is near failure when a tracking termination occurs within the
    next 16 transitions. Reuse the pool until the next simulator write.
    """

    window_keys = ("q", "v", "q1", "v1", "ctrl", "done", "valid")

    def __init__(self, capacity, worlds, device, holdout_fraction=0.1):
        if worlds < 2 or capacity < 1 or not 0 < holdout_fraction < 1:
            raise ValueError("Need separate training and held-out worlds")
        fields = {
            name: (width, torch.float32) for name, width in (("q", 27), ("q1", 27), ("v", 26), ("v1", 26), ("ctrl", 20), ("ema", 20), ("prev", 20))
        }
        fields.update({key: ((), torch.long) for key in ("step", "start", "end")})
        fields.update({key: ((), torch.bool) for key in ("done", "terminated", "valid")})
        super().__init__(capacity, worlds, device, fields, priorities=False)
        self.train_end = worlds - max(1, int(worlds * holdout_fraction))
        self.pools = {}

    def add(self, tr):
        self.pools.clear()
        super().add(tr)

    def _near_failure(self, window, span):
        key = (window, span)
        if key not in self.pools:
            rows = self._row(torch.arange(self.size, device=self.device))
            failures = self.data["terminated"][rows, : self.train_end]
            counts = torch.nn.functional.pad(failures.cumsum(0), (0, 0, 1, 0))
            count = self.size - window + 1
            end = (torch.arange(count, device=self.device) + span).clamp_max(self.size)
            self.pools[key] = (counts[end] > counts[:count]).flatten().nonzero().flatten()
        return self.pools[key]

    def sample(self, batch, window, *, generator=None, holdout=False, failure_frac=0.0, failure_horizon=16):
        if not 1 <= window <= self.size or not 0 <= failure_frac <= 1 or failure_horizon < 1 or (holdout and failure_frac):
            raise ValueError("Invalid replay window or failure sampling")
        lo, hi = (self.train_end, self.N) if holdout else (0, self.train_end)
        width = hi - lo

        def draw(size, n):
            return torch.randint(size, (n,), device=self.device, generator=generator)

        ids = draw((self.size - window + 1) * width, batch)
        if failure_frac:
            pool = self._near_failure(window, failure_horizon)
            n = int(batch * failure_frac)
            if len(pool) and n:
                ids[:n] = pool[draw(len(pool), n)]
            ids = ids[torch.randperm(batch, device=self.device, generator=generator)]
        batch = self.windows_at(ids // width, ids % width + lo, window)
        batch["mask"] *= batch["valid"].float().cumprod(1)
        return batch


def learn(env, agent, seed, stream, on_start, save, interval, graphs=True):
    """Keep the CUDA graph's normalizer buffers stable only for this run."""
    previous = RunningNorm.no_sync
    try:
        RunningNorm.no_sync = graphs
        _learn(env, agent, seed, stream, on_start, save, interval, graphs)
    finally:
        RunningNorm.no_sync = previous


def _learn(env, agent, seed, stream, on_start, save, interval, graphs):
    plan, device = agent.args, agent.dev
    noise, wm_rng, check_rng = [torch.Generator(device=device).manual_seed(seed + i) for i in (0, 1, 3)]
    optimizers = [agent.opt_wm, agent.opt_pi]
    mimic = agent.kind == "increment"
    if mimic:
        optimizers.append(agent.opt_v)
    update = WorldUpdate(agent, graphs)
    replay = PenReplay(plan.buffer_steps, plan.worlds, device, plan.holdout_fraction)
    obs, _ = env.reset(seed=seed)
    native = hasattr(env, "motion")
    motion = env.motion if native else env.command_manager.get_term("motion")
    tables = (motion.commands, motion.poses) if native else motion_tables(motion)
    if len(motion.ends if native else motion._trajectory_ends) != 9:
        raise ValueError("Expected all nine continuous multi-axis clips")
    if on_start:
        on_start(dict(obs=obs["policy"], ids=motion.trajectory_ids, step=motion.time_steps, actor=agent.pi.state_dict()))
    obs, _ = collect(env, agent, obs, replay, tables, noise, plan.warmup)
    for k in range(1, plan.rounds + 1):
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = plan.rate(k - 1)
        obs, resets = collect(env, agent, obs, replay, tables, noise, plan.steps(k) - plan.steps(k - 1))
        losses = []
        for _ in range(plan.wm_batches):
            batch = replay.sample(
                plan.wm_batch, plan.wm_window, generator=wm_rng, failure_frac=plan.failure_frac, failure_horizon=plan.failure_horizon
            )
            losses.append(update(wm_window(batch)))
        row = dict(round=k, steps=plan.steps(k) * plan.worlds, resets=resets, wm=float(torch.stack(losses).mean()))
        if k > plan.wm_only:
            stats = agent.policy_update((replay, tables))
            for key, value in zip(("policy", "critic", "imag_reward", "grad", "survival"), stats):
                if key != "critic" or mimic:
                    row[key] = float(value)
        report = k in (1, plan.wm_only + 1, plan.rounds) or k % 50 == 0
        if report:
            row["lr"] = agent.opt_pi.param_groups[0]["lr"]
            for key, opt in zip(("wm_updates", "pi_updates"), optimizers):
                steps = {int(state["step"]) for state in opt.state.values()}
                row[key] = steps.pop() if len(steps) == 1 else 0
            if row["wm_updates"] != k * plan.wm_batches or row["pi_updates"] != max(0, k - plan.wm_only):
                raise ValueError(f"Unexpected optimizer step counts at iteration {k}")
            with torch.no_grad():
                test = replay.sample(plan.wm_batch, plan.wm_window, holdout=True, generator=check_rng)
                row["holdout"] = float(agent.wm_loss(*wm_window(test)))
            print(row, flush=True)
        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        if k % interval == 0 or k == plan.rounds:
            save(k, agent, row)
