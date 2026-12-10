"""Learning curves of dexhand runs against the training wall clock: the evaluation inside training (its return,
success, object and fingertip errors) and the training reward per step of the trainer's log.

    python curves.py RUN_DIR [RUN_DIR ...] [--protocol dexhand_nominal] [--csv curves.csv] [--plot curves.webp]

--csv writes one row per evaluation and per logged update (kind eval / train); --plot draws four panels (return,
success, object error, training reward) against training minutes, one line per run, at twice the display size
(needs matplotlib and Pillow). The wall clock is the trainer's: it includes the first update's compilation and the
evaluations, not the process start-up or the engine library's build.
"""

import argparse
import csv
import json
from pathlib import Path

FIELDS = ("run", "kind", "update", "minutes", "return", "success", "object_mm", "fingertip_mm", "reward")


def rows_of(run, protocol):
    """The run's curve rows: its evaluations, then its logged updates."""
    f = run / f"eval_{protocol}.json"
    if not f.exists():
        raise FileNotFoundError(f"{f}: the run has no evaluation of protocol {protocol!r}")
    out = []
    res = json.loads(f.read_text())["results"]
    for u in sorted(res, key=int):
        x = res[u]
        out.append(dict(run=run.name, kind="eval", update=int(u), minutes=x["wall_s"] / 60, success=x["success_rate"],
                        object_mm=x["object_pos_mm"], fingertip_mm=x["fingertip_mm"], **{"return": x["return"]}))
    for line in (run / "log.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "update_s" in r and "rew_mean" in r:
            out.append(dict(run=run.name, kind="train", update=r["update"], minutes=r["wall_s"] / 60,
                            reward=r["rew_mean"]))
    return out


def plot(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import io

    import matplotlib.pyplot as plt
    from PIL import Image
    panels = (("return", "eval", "evaluation return (fraction of the maximum)", False),
              ("success", "eval", "success", False),
              ("object_mm", "eval", "object position error (mm)", True),
              ("reward", "train", "training reward per step", False))
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2), dpi=200)
    runs = list(dict.fromkeys(r["run"] for r in rows))
    for ax, (key, kind, label, log) in zip(axes, panels):
        for name in runs:
            pts = [(r["minutes"], r[key]) for r in rows if r["run"] == name and r["kind"] == kind]
            ax.plot(*zip(*pts), label=name, linewidth=1.4)
        ax.set_xlabel("training minutes")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
        if log:
            ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    Image.open(buf).save(path, lossless=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--protocol", default="dexhand_nominal")
    ap.add_argument("--csv")
    ap.add_argument("--plot")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    if not (args.csv or args.plot):
        ap.error("give --csv, --plot or both")
    rows = [r for run in args.runs for r in rows_of(Path(run), args.protocol)]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
    if args.plot:
        plot(rows, args.plot, args.title)


if __name__ == "__main__":
    main()
