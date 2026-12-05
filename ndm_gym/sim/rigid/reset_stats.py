# Ported from BlinkMimic (https://github.com/fuyichen0725/blinkmimic @ d264658, src/blinkmimic/env.py) under its MIT License:
#
# Copyright (c) 2026 Fuyi Chen
# Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Per-bin reset statistics of ``TrackingSim``: failure-focused resets (``--fail_reset``, InstantTrack), the averaging of a
step's episodes that share a bin (``--bin_fix``, BlinkMimic) and the mixing in of the evaluation-guided focus
(``--eprobe_share``, BlinkMimic; algos/eprobe.py). ``FailureResets``: the first two for HDMISim's one-clip reset."""

from __future__ import annotations

import torch

from ...motion.library import BIN_FRAMES, MotionLib


def bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """One EMA step (weight ``old`` on the old value) of the per-bin statistic ``stat`` for every bin among ``bins``,
    toward the mean of that bin's samples ``x``. ``index_put_`` with repeated bins keeps one arbitrary sample instead."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """``bin_ema`` over the samples whose weight ``wt`` is 1 (the others 0): fixed size, no host-side selection
    (train.py --reset_masked)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def previous_bins(motion: MotionLib) -> torch.Tensor:
    """Each bin's previous bin in its clip; a clip's first bin maps to itself."""
    prev = torch.arange(motion.num_bins, device=motion.bin_clip.device) - 1
    return torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)


def mix_failures(probs: torch.Tensor, bin_fail: torch.Tensor, bin_prev: torch.Tensor, share: float) -> torch.Tensor:
    """The reset distribution ``probs`` over bins with the part ``share`` moved to the bins before recent failure points:
    each bin's termination rate ``bin_fail`` goes to its previous bin (``previous_bins``). Unchanged while no bin has one."""
    fail = torch.zeros_like(bin_fail).index_add_(0, bin_prev, bin_fail)
    fail = fail / fail.sum().clamp(min=1e-6)
    return (1 - share) * probs + share * torch.where(fail.sum() > 0, fail, probs)


def mix_focus(probs: torch.Tensor, focus_q: torch.Tensor, share: float) -> torch.Tensor:
    """The reset distribution ``probs`` over bins with the part ``share`` drawn from ``focus_q`` instead (``--eprobe_share``)."""
    return (1 - share) * probs + share * focus_q


class FailureResets:
    """``--fail_reset`` and ``--bin_fix`` for a simulator that resets uniformly over one clip's start frames [0, n_start)
    (HDMISim, HDMI's training reset; train_hoi): the start range in bins of BIN_FRAMES frames; each bin's termination rate
    of the episodes that ended in it (at the frame their last step started from; a frame past the start range counts in
    its last bin), TrackingSim's statistic; the reset distribution over the bins with the share ``share`` moved to the bin
    before each failure point (mix_failures), uniform within a bin. While no episode has failed, the bins' probabilities
    are their widths: the uniform reset (another random stream)."""

    def __init__(self, n_start: int, n_frames: int, share: float, bin_fix: bool, device):
        if not 0 < share < 1:
            raise ValueError(f"--fail_reset must be in (0, 1), got {share}")
        self.nb, self.share, self.bin_fix = -(-n_start // BIN_FRAMES), share, bin_fix
        self.start = torch.arange(self.nb, device=device) * BIN_FRAMES
        self.end = torch.clamp(self.start + BIN_FRAMES, max=n_start)
        self.width = (self.end - self.start).float() / n_start
        self.frame_bin = torch.clamp(torch.arange(n_frames, device=device) // BIN_FRAMES, max=self.nb - 1)
        self.prev = torch.clamp(torch.arange(self.nb, device=device) - 1, min=0)  # the clip's first bin maps to itself
        self.fail = torch.zeros(self.nb, device=device)

    def sample(self, n: int) -> torch.Tensor:
        """n start frames."""
        bins = torch.multinomial(mix_failures(self.width, self.fail, self.prev, self.share), n, replacement=True)
        s, e = self.start[bins], self.end[bins]
        return s + (torch.rand(n, device=s.device) * (e - s).float()).long()

    def record(self, frames: torch.Tensor, term: torch.Tensor):
        """The ended episodes' last steps' start frames and termination flags (TrackingSim.step_tail's update)."""
        fb = self.frame_bin[frames]
        self.fail.mul_(0.999)
        if self.bin_fix:
            self.fail.copy_(bin_ema(self.fail, fb, term.float(), 0.9))
        else:
            self.fail.index_put_((fb,), 0.9 * self.fail[fb] + 0.1 * term.float())

    def record_masked(self, frames: torch.Tensor, term: torch.Tensor, done: torch.Tensor):
        """``record`` of the envs where ``done`` holds, fixed size (TrackingSim.step_tail_masked's update): with --bin_fix
        weighted by done; without it the ended episodes' values written by index into the statistic extended by one
        discarded slot that the other envs write to (one arbitrary episode per bin kept, as record's index_put_)."""
        fb = self.frame_bin[frames]
        f = torch.where(done.any(), self.fail * 0.999, self.fail)
        if self.bin_fix:
            self.fail.copy_(bin_ema_w(f, fb, term.float(), done.float(), 0.9))
            return
        ext = torch.cat((f, f.new_zeros(1)))
        ext.index_put_((torch.where(done, fb, self.nb),), 0.9 * f[fb] + 0.1 * term.float())
        self.fail.copy_(ext[: self.nb])
