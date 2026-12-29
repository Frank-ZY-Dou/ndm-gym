# Partner dance

Two G1s dance holding hands: one policy tracks a two-person InterHuman clip in which the two people hold hands.
SuperTrack and SuperMimic train the policy through imagined rollouts of the learned world model. A grip
(`--grip`) joins the held hands, a ball joint switched on where the reference holds them and the hands are within 5 cm,
and let go past 100 N; one state for the pair (`--shared_state`) makes the two robots one input of the world model and of
the policy ([the benchmark](../../benchmarks/g1_partner_dance/README.md)). InterHuman (CC BY-NC-SA 4.0) and SMPL are not
redistributed: `tools/convert_interhuman.py` retargets a clip, as for [Two G1s](two_g1s.md), and `tools/join_hands.py`,
the reference pass, brings the held hands together where the clip holds them and writes the hold windows into the clip's
record. The benchmark's seven clips are listed in its README.

```bash
python tools/join_hands.py data/interhuman/interhuman_2255.npz --out data/interhuman_hold/interhuman_2255.npz
ndm-train --config two-g1-hold-supertrack --motion_dir data/interhuman_hold/interhuman_2255.npz --seed 6 --log_dir logs/hold_st_2255_s6
ndm-train --config two-g1-hold-supermimic --motion_dir data/interhuman_hold/interhuman_2255.npz --seed 6 --log_dir logs/hold_sm_2255_s6
# either run's measures (hold share, pair offset; the grip's share, releases and force), three evaluations from the first frame
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip \
    --motion_dir data/interhuman_hold/interhuman_2255.npz --turn 3.46 --repeats 3 --out_json <run>.json
```

| configuration | from Two G1s' | the tuning round's single changes | the round's pick |
|---|---|---|---|
| `two-g1-hold-supertrack` | `two-g1-supertrack` with `--grip --shared_state`, to 15,000 iterations | `--st_fail_w 10`, `--st_balance_w 2`, `--lr 2e-4`, `--imag_start_perturb 0.3` | none |
| `two-g1-hold-supermimic` | `two-g1-supermimic` with `--grip --shared_state --lr 2e-4`, to 15,000 iterations | `--reward_std_scale 0.5`, `--action_noise 0.2`, `--lr 2e-4`, `--imag_start_perturb 0` | `--lr 2e-4` |

The tuning round ran each configuration as it was before its pick, and each with one change (`ndm-train --config
two-g1-hold-supertrack --st_fail_w 10 …`, `ndm-train --config two-g1-hold-supermimic --reward_std_scale 0.5 …`), on 1995
and 2255 with seed 5 ([the round's results](../../benchmarks/g1_partner_dance/results.md)); the results use seeds 6-8
([the rules](../../benchmarks/g1_partner_dance/README.md#rules), [the measures](../../benchmarks/g1_partner_dance/README.md#measures)).

![Two G1s holding hands on InterHuman clip 2255: a preview of the partner dance](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/partner_dance/preview_2255.webp)

*A preview, not a result: one run of `two-g1-hold-supertrack` (seed 3, outside the benchmark's seeds) on InterHuman clip
2255, its last checkpoint (iteration 15,000), evaluated once from the clip's first frame with the grip; blue ghosts: the
references. In this evaluation the held hands are within 5 cm in 99% of the frames where the reference holds them, and
the MPJPE is 63.8 mm in the world frame, 24.7 mm root-relative. The benchmark's results will replace it.*

Render of InterHuman clip 2255 (CC BY-NC-SA 4.0), retargeted to the G1, with the held hands joined; shared under that
license, not the MIT license (see [NOTICE](../../NOTICE)).
