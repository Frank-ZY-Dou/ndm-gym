"""The speed chart of the README and docs/speed.md: one row per measurement, our time per step as a bar against the baseline's at full width, and
the speedup with its baseline on the right. Drawn at twice the display size for sharp text.

Usage: python tools/make_speedup_chart.py docs/media/speedups.webp
"""

import sys

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
# (label, second line, speedup, baseline): 4,096 parallel worlds in every row (HDMI's scenes, the median of three, and two G1s: SuperTrack's
# acceleration model and SuperMimic's increment or semi-implicit model, the MLPs as bf16 copies with the fused step and the Transformer as one
# kernel, benchmarks/ndm_speed/results.md;
# the G1 on LAFAN1's replay windows: SuperTrack's acceleration MLP and SuperMimic's semi-implicit MLP as bf16 copies with the fused step
# beside Steel's fastest setting that passes the accuracy criteria, medians of three processes, the run beside RWM's step in docs/speed.md)
# but the Adroit door's, at 16,384 worlds, the acceleration and the increment model as bf16 copies against MuJoCo Warp
# (benchmarks/adroit_door/results_a100.md),
# the racing quadrotor's: the fused step in fp32 with the network as one kernel, on the acceleration and on the increment model, against MuJoCo Warp
# (benchmarks/quadrotor_racing_tracking/results_a100.md),
# the Wuji piano's: the task's PianoDynamics with its networks in bf16 (compiled, one CUDA graph) on the policy's observed state against
# MuJoCo Warp's control step of the full scene, SuperTrack's horizon-3 model (the other three within 1 %; benchmarks/wuji_piano/results_a100.md),
# robomimic's Transport: the acceleration and the increment model of the configurations' seed-0 runs without the smoothness term as bf16
# copies (compiled, one CUDA graph) against MuJoCo Warp's control step of the training's scene
# (benchmarks/robomimic_manipulation_tracking/results.md),
# ALOHA's Transfer Cube: the same for its two configurations, also of their seed-0 runs without the smoothness term
# (benchmarks/aloha_bimanual_tracking/results.md),
# MIMIC-MJX's stick insect: the acceleration and the increment model of the configurations' seed-13 runs as bf16 copies (compiled, one CUDA
# graph) against MuJoCo Warp's control step of the training's body (benchmarks/mimic_mjx_animal_tracking/results.md),
# RoboKit's, whose bars are its examples' whole planning time at the planner's own worlds on the acceleration and on the
# increment model, the median over twenty plans (planner seeds 0-9, twice), with the simulation step's speedup in the second
# line and the model in a third (benchmarks/robokit_ndm/results.md), and mbrl-lib's, whose bars
# are the planner's time per executed step on the acceleration and on the increment model (timed in one session), the median
# over three planner seeds, with the step's speedup at 4,096 worlds in the second line and the model in a third, after a
# newline (benchmarks/mbrl_lib/results.md), and the G1's forward step and gradient on NablaEngine's own scene, SuperTrack's acceleration MLP and SuperMimic's
# semi-implicit MLP against NablaEngine's fastest form (benchmarks/ndm_speed/results.md); every number is that of the README's speed table or of the notes
# under it, the piano's that of docs/speed.md
ROWS = [
    ("NDM simulation", "HDMI's scenes\nacceleration model", 29.1, "vs Isaac Lab + MuJoCo-Warp"),
    ("NDM simulation", "HDMI's scenes\nincrement model", 29.6, "vs Isaac Lab + MuJoCo-Warp"),
    ("NDM simulation", "G1 boxing\nacceleration model", 74.5, "vs Isaac Lab + MuJoCo-Warp"),
    ("NDM simulation", "G1 boxing\nsemi-implicit model", 71.8, "vs Isaac Lab + MuJoCo-Warp"),
    ("NDM simulation", "G1, LAFAN1 windows\nacceleration model", 17.0, "vs Steel, fastest passing setting"),
    ("NDM simulation", "G1, LAFAN1 windows\nsemi-implicit model", 16.1, "vs Steel, fastest passing setting"),
    ("NDM simulation", "Adroit door\nacceleration model", 69.7, "vs MuJoCo Warp"),
    ("NDM simulation", "Adroit door\nincrement model", 64.3, "vs MuJoCo Warp"),
    ("NDM simulation", "racing quadrotor\nacceleration model", 22.8, "vs MuJoCo Warp"),
    ("NDM simulation", "racing quadrotor\nincrement model", 22.6, "vs MuJoCo Warp"),
    ("NDM simulation", "Wuji piano\nSuperTrack's model", 1530.5, "vs MuJoCo Warp"),
    ("NDM simulation", "robomimic's Transport\nacceleration model", 765.1, "vs MuJoCo Warp"),
    ("NDM simulation", "robomimic's Transport\nincrement model", 756.9, "vs MuJoCo Warp"),
    ("NDM simulation", "ALOHA's Transfer Cube\nacceleration model", 126.3, "vs MuJoCo Warp"),
    ("NDM simulation", "ALOHA's Transfer Cube\nincrement model", 134.8, "vs MuJoCo Warp"),
    ("NDM simulation", "MIMIC-MJX's stick insect\nacceleration model", 46.0, "vs MuJoCo Warp"),
    ("NDM simulation", "MIMIC-MJX's stick insect\nincrement model", 46.1, "vs MuJoCo Warp"),
    ("RoboKit planning", "G1 carrying; step 10.0×\nacceleration model", 3.0, "vs MuJoCo Warp"),
    ("RoboKit planning", "G1 carrying; step 8.7×\nincrement model", 3.0, "vs MuJoCo Warp"),
    ("RoboKit planning", "G1 climbing; step 3.8×\nacceleration model", 1.8, "vs MuJoCo Warp"),
    ("RoboKit planning", "G1 climbing; step 4.8×\nincrement model", 1.8, "vs MuJoCo Warp"),
    ("RoboKit planning", "Go2 jumping; step 3.2×\nacceleration model", 2.1, "vs MuJoCo Warp"),
    ("RoboKit planning", "Go2 jumping; step 3.3×\nincrement model", 2.2, "vs MuJoCo Warp"),
    ("mbrl-lib planning", "cart-pole; step 17.7×\nacceleration model", 20.8, "vs MuJoCo Warp"),
    ("mbrl-lib planning", "cart-pole; step 17.7×\nincrement model", 20.9, "vs MuJoCo Warp"),
    ("mbrl-lib planning", "pusher; step 8.7×\nacceleration model", 9.9, "vs MuJoCo Warp"),
    ("mbrl-lib planning", "pusher; step 8.8×\nincrement model", 10.5, "vs MuJoCo Warp"),
    ("G1 forward step", "acceleration model", 11.2, "vs NablaEngine"),
    ("G1 forward step", "semi-implicit model", 11.2, "vs NablaEngine"),
    ("G1 rollout gradient", "32 steps\nacceleration model", 9.09, "vs NablaEngine"),
    ("G1 rollout gradient", "32 steps\nsemi-implicit model", 9.11, "vs NablaEngine"),
    ("Transformer NDM", "HDMI's scenes\nacceleration model", 6.3, "vs Isaac Lab + MuJoCo-Warp"),
    ("Transformer NDM", "HDMI's scenes\nincrement model", 6.3, "vs Isaac Lab + MuJoCo-Warp"),
    ("Transformer NDM", "G1 boxing\nacceleration model", 16.5, "vs Isaac Lab + MuJoCo-Warp"),
    ("Transformer NDM", "G1 boxing\nincrement model", 16.5, "vs Isaac Lab + MuJoCo-Warp"),
]
S = 2  # drawing scale
W, ROW_H, PAD = 860 * S, 86 * S, 18 * S
BLUE0, BLUE1, GREY, INK, MUTED, LINE = (13, 90, 158), (52, 150, 214), (226, 226, 226), (26, 28, 32), (90, 96, 104), (232, 232, 232)


def font(name, size):
    return ImageFont.truetype(FONT_DIR + name, size * S)


def fmt(x):
    """As the README's table has it: the digits written above, and from 100 on none behind the point."""
    return f"{x}×" if x < 99.95 else f"{x:,.0f}×"


def main(out):
    H = PAD * 2 + ROW_H * len(ROWS)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((S, S, W - 2 * S, H - 2 * S), radius=16 * S, outline=(218, 220, 224), width=S, fill=(255, 255, 255))
    lab, big, small = font("DejaVuSansMono.ttf", 13), font("DejaVuSans-Bold.ttf", 25), font("DejaVuSans.ttf", 12)
    x0, x1 = 236 * S, 626 * S  # the bars
    for i, (l1, l2, speed, base) in enumerate(ROWS):
        y = PAD + i * ROW_H
        if i:
            d.line((PAD, y, W - PAD, y), fill=LINE, width=S)
        lines = [l1, *l2.split("\n")] if l2 else [l1]  # the label, and one or two lines below it
        ty = y + (33, 22, 12)[len(lines) - 1] * S
        for k, text in enumerate(lines):
            d.text((PAD + 14 * S, ty + 21 * k * S), text, font=lab, fill=INK)
        by = y + 33 * S
        d.rounded_rectangle((x0, by + 16 * S, x1, by + 22 * S), radius=3 * S, fill=GREY)  # the baseline: full width
        bw, bh = max(round((x1 - x0) / speed), 12 * S), 8 * S
        bar = Image.new("RGB", (bw, bh))
        bd = ImageDraw.Draw(bar)
        for k in range(bw):  # a left-to-right gradient, pasted through a rounded mask
            t = k / max(bw - 1, 1)
            bd.line((k, 0, k, bh), fill=tuple(round(a + (b - a) * t) for a, b in zip(BLUE0, BLUE1)))
        mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=bh // 2, fill=255)
        im.paste(bar, (x0, by - S), mask)
        sp = fmt(speed)
        d.text((W - PAD - 14 * S - d.textlength(sp, font=big), y + 12 * S), sp, font=big, fill=BLUE0)
        d.text((W - PAD - 14 * S - d.textlength(base, font=small), y + 50 * S), base, font=small, fill=MUTED)
    im.save(out, lossless=True) if out.endswith(".webp") else im.save(out)
    print(out, im.size)


if __name__ == "__main__":
    main(sys.argv[1])
