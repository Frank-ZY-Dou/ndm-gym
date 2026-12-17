# Tool use under task forces: the Sharpa Wave hand with a hammer, a saw and a knife (plan)

This is a study plan. No policy has been trained yet, and no results are reported here. Every setting marked *fixed in the
draft pull request* is set there, before any run.

## Question

Can policies trained through a world model keep a tool in a dexterous hand while the task pushes back on it, through
repeated impacts or sustained resistance along a stroke? How much simulator interaction do they need, compared with a
residual-RL grasp controller?

The library's hand-object tasks ([the task](../../docs/tasks/hand.md)) track a reference of the hand and a free object;
nothing outside the hand and the floor acts on the object. Here the tool meets the forces of its work, as in Grasp to Act
(H. Gupta, M. A. Mirzaee, W. Yuan, [arXiv:2602.20466](https://arxiv.org/abs/2602.20466)), from which the three tasks are
adapted.

## Plan

| | |
|---|---|
| hand | the Sharpa Wave right hand, 22 actuated finger joints, on a position-controlled floating palm (three slides, three hinges) |
| simulator | MuJoCo-Warp, through the library's hand-object pipeline (`ndm_gym.train_hand`, `ndm_gym.evaluate_hand`) |
| tasks | Hammer, Saw, Cut |
| conditions | SuperTrack, SuperMimic, and Grasp to Act's residual PPO finger policy re-implemented from the paper |
| primary measure | simulator interaction to reach a target success, under a cap, the same for all conditions |
| GPUs | each run alone on one A100- or H100-class GPU |

## The hand

The hand-object pipeline reads a hand from its scene (`ndm_gym/robots/hands.py`). The scene's actuators are the palm's three
slides and three hinges followed by the finger hinges. It has the sites `right_palm` and `right_<finger>_tip`, and the object
body `right_object`. The scene comes from one of two sources, chosen in the draft pull request:

- **SPIDER's retargets.** SPIDER ([facebookresearch/spider](https://github.com/facebookresearch/spider)) states that its
  `retarget_full` release covers the Sharpa hand. If the release has Sharpa scenes in the layout the pipeline reads, a
  task list pinned to that revision fetches them through `tools/download_hand_clips.py`, which checks every file's checksum.
- **MuJoCo Menagerie's `sharpa_wave`** (Apache-2.0, derived from
  [sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)), adapted. Its right hand
  has a fixed base, `<general>` position-servo actuators, fingertip sites named `right_<finger>_fingertip` and no palm site.
  Its palm collides through 32 meshes. The adaptation adds the floating palm and its actuators and renames the sites. Its
  collision geometry is either kept, if its MuJoCo-Warp step time allows, or replaced by primitives. The time per step is
  reported beside the XHand scene's.

Either source is pinned to a commit or revision, and each downloaded file is checked against its SHA-256 sum. The Sharpa
hand's tactile sensing is not modelled.

## Tasks

The tool is the scene's one object, so the hand-object state `(q, qd, p, R, v, w)` does not change. The nail and the work
surfaces are fixed geometry. The tools' masses follow Grasp to Act's real-world tools, and so do the strike and stroke counts.

| task | tool | what the task does to the tool | episode |
|---|---|---|---|
| Hammer | claw hammer, 520 g | impacts: the head strikes a fixed nail head (real contacts) | 4 strikes |
| Saw | hand saw, 365 g, fingers through the handle's loop | resistance along the stroke while the blade is in the cut region | 12 forward-and-back strokes |
| Cut | knife, 155 g | resistance along the stroke and a reaction against the blade while it is in the cut region | 16 forward-and-back strokes |

**Forces.** As in Grasp to Act, the material is not simulated. A resisting force `-k_res (v · d) d` acts on the tool's
working point, where `v` is that point's velocity and `d` the stroke direction. A fixed reaction force acts where the task has
one. Both act only while the working point is inside the task's cut region. That makes them functions of the state alone, so
the world model can learn them from the simulator's transitions; neither depends on the reference frame. They are applied in
`ndm_gym/sim/rigid/hand_sim.py` behind a `train_hand` and `evaluate_hand` option that is off by default, so the existing hand
tasks are unchanged. The constants are *fixed in the draft pull request*, at values where the reference's position targets
alone, with no policy, fail to hold the tool through the nominal episode.

**References.** Each task needs a reference of the Sharpa hand's joints and the tool's pose, written as the scene and
`trajectory_kinematic.npz` that `ndm_gym.motion.sources.spider` reads. The source is *fixed in the draft pull request*.
Options are SPIDER clips with these tools, a retarget of a recorded human demonstration, or a scripted reference: keyframed
grasp poses and the tool's stroke path. Whichever source is used, it is published pinned with checksums, and its licence is
stated.

## Conditions

All three share the scenes, the forces, the references, the evaluation starts and the tuning budget.

- **SuperTrack** and **SuperMimic**, on the library's hand world models, starting from the named configurations
  `hand-supertrack-fast` and `hand-supermimic-fast`.
- **Grasp to Act, re-implemented.** No code of theirs is released, so none is copied. The re-implementation has three parts:
  - grasp synthesis about the reference's wrist pose: finger closing rates are randomized, closing stops at a torque
    threshold, and candidates are ranked by their wrench-space stability score;
  - the wrist following the reference;
  - a PPO policy, an LSTM of 512 units and an MLP of 512 and 256, giving residual corrections of the finger joints.

  It runs on this library's simulator and task, as HDMI's PPO does in `ndm_gym/algos/ppo_hoi.py`.

The **grasp** and the **action space** are *fixed in the draft pull request* (a sketch of both, before any code, follows this
list):

- **Grasp:** Grasp to Act's synthesized grasp is given to all three conditions as the reference's finger pose at grasp onset.
  Its effect is reported on its own.
- **Action space:** Grasp to Act corrects the fingers only, while SuperTrack and SuperMimic offset the palm and the fingers.
  Either a fingers-only option is added to `train_hand` and used by all three, or each condition keeps its own action space
  and the difference is stated beside every result.

The two decisions as code, in a sketch for the draft pull request to settle. None of these names is in the library yet.

```python
# Grasp: one synthesized grasp, given to all three conditions.
grasp = synthesize_grasp(scene, ref, frame=grasp_onset, seed=0)  # once per task, saved with the study
ref = ref.with_finger_pose(grasp.q_fingers, from_frame=grasp_onset)

# Action space: fingers only, the palm on its reference pose.
def setpoint(task, a, f):
    target = task.ref.q[task.ref.next_frame(f)].clone()
    target[..., task.kin.finger_joints] += task.scale[task.kin.finger_joints] * a
    return target.clamp(task.kin.q_lo, task.kin.q_hi)
```

## Measures

The evaluation follows `ndm_gym.evaluate_hand`. It uses each run's last checkpoint on a fixed set of starts: the nominal
start and perturbed ones, the same for every condition. It also replays the reference's position targets with no policy,
from the same starts, for comparison. An episode succeeds if all three hold:

- **held:** the tool stays in the hand to the end of the episode;
- **slip:** the tool's pose relative to the palm, from grasp onset to the end, changes by less than a translation threshold
  (cm) and a rotation threshold (degrees);
- **Hammer only, strike speed:** at each of the 4 strikes, the head's speed along the strike direction, measured in physics
  when it first touches the nail head, reaches a minimum.

These are proxies for Grasp to Act's measures, which state no thresholds. The thresholds, the target success, the
interaction cap and the number of evaluation starts are *fixed in the draft pull request*.

The **primary measure** is the simulator interaction each condition needs to reach the target success, under the cap. Its
wall-clock time and success at matched budgets are reported beside it, along with the tool's tracking errors and the slip.
Every seed is reported, on seeds 0-2.

## Stages

1. **The Sharpa hand on existing clips.** The hand's scene loads through `hand_joints` and `hand_keypoints`. SuperTrack and
   SuperMimic then run on existing hand-object clips, with a render and the step time beside the XHand's.
2. **The three tasks, first checks.** On the nominal start with the forces on, the reference's targets alone do not hold the
   tool, and a scripted firm grasp does. On Hammer, a scripted swing reaches the strike-speed minimum.
3. **SuperTrack and SuperMimic** on the three tasks.
4. **The re-implemented Grasp to Act baseline** on the same tasks.

Stages 1 and 2 have CPU tests in `tests/`, with stub world models where needed.

## Related work in this repository

- **Adroit Hammer** ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11), [task](../../docs/tasks/adroit_suite.md))
  uses the Adroit hand. It scores the nail's final position within 10 mm of its goal, and no force or strike speed is
  measured. Here Hammer scores grip under impact and a minimum strike speed, on a different hand and simulator.
- **Hand-object tracking** ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
  [#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
  [#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18)) supplies the pipeline. It includes stirring a beaker, tracked with
  no resistance on the tool.

## Not in scope

- Simulating the material itself: driving the nail into a board, a saw kerf, or the cucumber's cut.
- Tactile sensing.
- Real hardware.
- Grasp to Act's perception front end (FoundationPose, HaMeR), which would only be needed if the references came from RGB-D
  video.
