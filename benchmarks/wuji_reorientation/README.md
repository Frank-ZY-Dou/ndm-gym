# Wuji Hand 2 in-hand cube reorientation

Can expert transitions used only to pretrain the world model reduce the online interaction needed to learn goal-conditioned cube reorientation? This draft claims the fixed-base Wuji Hand 2 right-hand task. Each trial asks the hand to rotate a free cube to a target orientation and hold it there.

I have replayed Wuji’s released PPO controller in MuJoCo and collected pilot transitions. The planned NDM Gym comparison has four conditions: SuperTrack and SuperMimic, each with either a randomly initialized world model or a world model pretrained on the same PPO dataset. The actors start from matched random initializations within each method and collect their own online experience. I will report native success, drops and timeouts on shared evaluation goals at matched online budgets, alongside the number of expert transitions and pretraining cost.

The earlier [Allegro draft](https://github.com/Frank-ZY-Dou/ndm-gym/pull/1) introduced a reorientation reference environment. This contribution focuses on learning a goal-conditioned policy and measuring the effect of expert data on its world model. [Official Wuji controller and assets](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27)
