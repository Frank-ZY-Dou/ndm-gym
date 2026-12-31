"""Animated WebP grids for the README and the tasks' pages: rendered clips as the tiles of one synchronized loop, with names in the margins only.

The --clip tiles fill rows of --columns in their order (a shorter last row centred). With --block NAME COLS ROWS [W H], the
clips that follow fill that block's COLS x ROWS cells of --tile (or W x H) instead, each the first cells where it fits, row by
row (a clip may span ROWS x COLS cells, given after its box), with NAME above the block; the blocks, equally tall, fill rows of
--columns (or rows of the counts --row_blocks gives), --block_gap apart, each row centred.
A clip is an animated WebP (read with Pillow, by its frames' durations) or anything ffmpeg reads; it starts at START s
(default 0), shows its whole frame or the box X Y W H in its pixels, and is scaled to its tile (Lanczos; the frame or the box
must have the tile's aspect). --speed F plays the clips that follow it F times as fast (default 1; 0.5 is half speed), START
in the clip's own seconds. The tiles start together at --fps. A tile that ends sooner holds its last frame until the
longest one ends (or --seconds pass); then all hold --hold s more and the loop restarts. Names stand in the margins only:
--col_labels above the columns, --row_labels left of the rows ("\\n" breaks a line), --names above each tile (tiles of
different things, e.g. tasks), or the blocks' names. Nothing is drawn on the tiles, which keep the NDM Gym marks of their
renders; --mark draws one mark at the right end of the top band instead, for boxes that leave the renders' marks out (an
error where it would touch a name).

Two looks: by default dark margins and small grey names, as the hand-object grid (benchmarks/xhand_tracking/scripts/hand_grid.py);
with --light, white margins and gaps and bold names that grow with the tile, as the teaser. The WebP is lossy at --quality,
with a key frame at least every KMAX frames (tools/hoi_gallery.py explains why); a file larger than --max_mb is an error.
Needs Pillow, and ffmpeg for clips other than WebP.

The pages' grids, from the repository's root:
  M=docs/media
  C="dance1_subject2 fightAndSports1_subject1 jumps1_subject1 sprint1_subject2 fallAndGetUp2_subject2 fight1_subject2"
  python tools/make_grid.py $M/final/grid.webp --columns 2 --tile 320 187 --fps 12 --col_labels "MLP world model" "Transformer world model" \\
      --row_labels "dance1\\nsubject2" "fightAndSports1\\nsubject1" "jumps1\\nsubject1" \\
                   "sprint1\\nsubject2" "fallAndGetUp2\\nsubject2" "fight1\\nsubject2" \\
      $(for c in $C; do echo --clip $M/final/$c.webp --clip $M/rf/$c.webp; done)
  python tools/make_grid.py $M/musclevae/policies/grid.webp --columns 2 --tile 400 225 --fps 15 --col_labels walk run \\
      --clip $M/musclevae/policies/walk.webp --clip $M/musclevae/policies/run.webp
  T="move_suitcase carry_box_over_shoulder carry_and_place_bread_box move_foam move_stool-climb push_box push_door-hand open_door-feet
     open_foldchair-sit roll_ball-hand topple_wood_board_and_cross truman"
  python tools/make_grid.py $M/hoi/policies/grid.webp --columns 3 --tile 320 180 --quality 55 --names $T \\
      $(for t in $T; do echo --clip $M/hoi/policies/$t.webp; done)
  python tools/make_grid.py $M/robokit/grid.webp --columns 3 --tile 320 208 --hold 0.5 --col_labels "G1 box carrying" "G1 climbing" "Go2 jumping" \\
      --clip $M/robokit/g1_carry.webp --clip $M/robokit/g1_climb.webp --clip $M/robokit/go2_jump.webp
  python tools/make_grid.py $M/mbrl/grid.webp --columns 2 --tile 400 300 --col_labels cart-pole pusher --clip cartpole.mp4 --clip pusher.mp4
      (tools/render_mbrl.py's renders)
  python tools/make_grid.py $M/quadrotor/grid.webp --columns 3 --tile 320 180 --quality 45 --hold 0.8 --max_mb 8 --col_labels ellipse lemniscate "race track" \\
      --row_labels "autonomous\\nSuperTrack" "autonomous\\nSuperMimic" "piloted\\nSuperTrack" "piloted\\nSuperMimic" \\
      $(for r in st sm stp smp; do for t in ellipse lemniscate race_track; do echo --clip ${r}_$t.webp; done; done)
      (tools/render_quadrotor.py's renders of 9 s, one lap each, at 20 fps; the piloted ones with --path_seconds 2)
  python tools/make_grid.py $M/robomimic/grid.webp --columns 3 --tile 320 180 --quality 50 --hold 0.8 --max_mb 6 \\
      --col_labels Lift Square "Transport (4x speed)" --row_labels SuperTrack SuperMimic \\
      $(for r in st sm; do for t in lift square transport; do echo --clip $M/robomimic/${t}_$r.webp; done; done)
      (tools/render_robomimic.py's renders of each case's run with the lowest object error among those whose own unperturbed
      rollout passes the success test and the motion check, 640 x 360 at 20 fps, Transport at --speed 4 and --quality 55)
  python tools/make_grid.py $M/animals/grid.webp --columns 2 --tile 512 288 --quality 50 --hold 0.8 --max_mb 6 \\
      --col_labels SuperTrack SuperMimic --clip $M/animals/stick_st.webp --clip $M/animals/stick_sm.webp
      (tools/render_animal.py's renders, 640 x 360 at 20 fps, of each algorithm's run with the lowest bodies' error on clips
      0-9, seed 14 for both: clip 3 from its first frame, --world 3 --distance 2 --title SuperTrack / SuperMimic)
  python tools/make_grid.py $M/h1/grid.webp --columns 3 --tile 320 180 --quality 50 --hold 0.8 --max_mb 6 --col_labels walk run dance \\
      --row_labels SuperTrack SuperMimic $(for r in st sm; do for t in walk run dance; do echo --clip $M/h1/${t}_$r.webp; done; done)
      (tools/render_humanoid.py's renders of seed 9's rollouts, 8 s windows of walk2_subject3, run1_subject2, dance1_subject1 (--start 16, 59, 56), 640 x 360, --quality 55)
  python tools/make_grid.py $M/multibody/grid.webp --columns 3 --tile 320 240 --fps 25 \\
      --names "MuJoCo, 32 dominoes" "RigidFormer, trained on 8" "MLP, trained on 32" \\
              "CEM on MuJoCo, 10 blocks" "CEM on the RigidFormer, trained on 10" "CEM on the MLP, trained on 10" \\
      --clip truth.webp --clip rf.webp --clip mlp.webp --clip cem_mujoco.webp --clip cem_rf.webp --clip cem_mlp.webp
      (640 x 480 renders at 25 fps, half speed, in tools/render_mbrl.py's look: the first 32-frame window of the first test episode at
      32 dominoes, played three times, and the first planning episode at 10 blocks, each model at the seed with its median 32-frame error)
The teaser uses 6 s of the animations in docs/media. The twenty-seven blocks form nine rows, laid out on 256 x 192 cells
and scaled to a width of 1920 before the clips are decoded. Each tile uses a box
that leaves the render's mark out (one mark drawn, --mark). The first row shows two partner dances, Wuji's overhead
camera with the goal counter at 1.25 times the source speed, and the ALOHA transfer at 1.425 times the source speed.
The three PMM blocks in the second row each hold one 692 x 388 tile as tall as two cells, rendered at twice the scale (benchmarks/pmm_locomotion/render.py's teaser tiles: 0.2-6.2 s,
6.2-12.2 s and 13.4-19.4 s of one run of its held-key route, the held keys in a corner, no mark); multi-body contact a block
of one 244 x 388 tile, a render at twice the scale (docs/media/multibody/teaser_dominoes.webp: the RigidFormer trained on 8
dominoes predicting a chain of 32, open loop, the grid's middle top clip at 488 x 776, no mark). Per hand and object,
the run of the hand grids from the algorithm whose configuration has the lower mean object error (docs/teaser.md's table
of the runs); the XHand's apple from SuperMimic's, as none of SuperTrack's three runs is within the motion check's bounds; the H1's run
from SuperTrack's and its dance and walk from SuperMimic's renders, as the two configurations' return and success are level.
HDMI's tasks and Square at 1.5 times their animations' speed, the hands' pour tube and making tea at 2 and 2.5 times (real
time and 1.25 times), the Adroit animations at half speed (the hammer from 1 s), Transport from 3 s of its animation at four
times real time, the Wuji piano's episode in two windows, the piloted race track a box of the quadrotor grid's SuperTrack tile,
a row of four 2 x 2 NeDO deformable-interaction scenes, and a last row of the H1's walk, the XHand's apple, the piloted ellipse and
lemniscate (boxes of the quadrotor grid's SuperTrack tiles) and the block pushing planned on the RigidFormer (a box of the
multi-body grid):
  M=docs/media H=docs/media/hand
  python tools/make_grid.py $M/teaser.webp --light --mark --columns 4 --row_blocks 3 3 4 2 3 5 2 1 4 \\
      --tile 256 192 --seconds 6 --quality 26 --max_mb 15.5 --output_width 1920 \\
      --block "G1 partner dance" 2 1 420 388 --clip $M/partner_dance/grid.webp 0 202 292 239 221 \\
      --clip $M/partner_dance/grid.webp 0 526 292 239 221 \\
      --block "Wuji cube rotation" 1 1 492 388 --speed 1.25 --clip $M/wuji_reorientation/reorientation.webp 0 561 0 558 440 \\
      --block "ALOHA cube transfer" 1 1 744 388 --speed 1.425 --clip $M/aloha/transfer_cube_st.webp 0 40 36 560 292 \\
      --speed 1 \\
      --block "PMM locomotion · start and sprint" 1 1 692 388 --clip $M/pmm/teaser_start.webp 0 0 0 1384 776 \\
      --block "PMM locomotion · cuts and reversal" 1 1 692 388 --clip $M/pmm/teaser_cuts.webp 0 0 0 1384 776 \\
      --block "PMM locomotion · sprint and stop" 1 1 692 388 --clip $M/pmm/teaser_stop.webp 0 0 0 1384 776 \\
      --block "LAFAN1 tracking" 3 2 --clip $M/final/dance1_subject2.webp 2.33 40 0 281 211 \\
      --clip $M/final/fight1_subject2.webp 3.42 93 13 245 184 --clip $M/final/jumps1_subject1.webp 2 70 20 248 186 \\
      --clip $M/final/fallAndGetUp2_subject2.webp 1.17 55 34 267 200 --clip $M/final/sprint1_subject2.webp 1.5 61 26 260 195 \\
      --clip $M/final/fightAndSports1_subject1.webp 0.5 110 12 271 203 \\
      --block "H1 tracking" 1 2 --clip $M/h1/run_st.webp 0 130 30 373 280 --clip $M/h1/dance_sm.webp 0 112 30 373 280 \\
      --block "G1 boxing" 2 2 --clip $M/boxing/selections_1566.webp 2 2 56 645 484 2 2 \\
      --block Muscles 2 2 --clip $M/musclevae/policies/walk.webp 0.5 0 44 800 298 1 2 \\
      --clip $M/musclevae/policies/run.webp 0.5 0 44 800 298 1 2 \\
      --block "Human-object interaction" 6 2 --speed 1.5 --clip $M/hoi/policies/move_suitcase.webp 0 66 8 268 201 \\
      --clip $M/hoi/policies/carry_box_over_shoulder.webp 0 36 21 268 201 --clip $M/hoi/policies/carry_and_place_bread_box.webp 0 30 22 268 201 \\
      --clip $M/hoi/policies/move_foam.webp 0 66 8 268 201 --clip $M/hoi/policies/move_stool-climb.webp 0 66 8 268 201 \\
      --clip $M/hoi/policies/push_box.webp 0 39 0 296 222 --clip $M/hoi/policies/push_door-hand.webp 0 30 17 268 201 \\
      --clip $M/hoi/policies/open_door-feet.webp 0 62 17 268 201 --clip $M/hoi/policies/open_foldchair-sit.webp 0 36 17 268 201 \\
      --clip $M/hoi/policies/roll_ball-hand.webp 0 66 8 268 201 --clip $M/hoi/policies/topple_wood_board_and_cross.webp 0 32 20 268 201 \\
      --clip $M/hoi/policies/truman.webp 0 44 0 268 201 \\
      --block "RoboKit planning" 2 2 --speed 1 --clip $M/robokit/g1_carry.webp 0.2 375 100 343 520 2 1 \\
      --clip $M/robokit/g1_climb.webp 1 150 0 700 525 --clip $M/robokit/go2_jump.webp 1 150 80 640 480 \\
      --block XHand 3 2 --clip $H/xhand_supertrack_oakink_a01002.webp 0 150 20 560 420 \\
      --clip $H/xhand_supertrack_can.webp 0 190 90 480 360 --clip $H/xhand_supertrack_mustard_bottle.webp 0 195 85 480 360 \\
      --clip $H/xhand_supertrack_mug.webp 0 185 85 480 360 --speed 2 --clip $H/xhand_supertrack_pour_tube.webp 0 150 100 533 400 \\
      --speed 2.5 --clip $H/xhand_supertrack_tea.webp 0 120 28 653 490 \\
      --block "Allegro hand" 3 2 --speed 1 --clip $H/allegro_supertrack_apple.webp 0 146 7 564 423 \\
      --clip $H/allegro_supertrack_oakink_a01002.webp 0 97 0 560 420 --clip $H/allegro_supertrack_can.webp 0 140 10 600 450 \\
      --clip $H/allegro_supertrack_mustard_bottle.webp 0 150 0 600 450 --clip $H/allegro_supermimic_mug.webp 0 130 0 600 450 \\
      --speed 2.5 --clip $H/allegro_supertrack_tea.webp 0 150 80 560 420 \\
      --block "Inspire hand" 2 2 --speed 1 --clip $H/inspire_supertrack_apple.webp 0 200 90 480 360 \\
      --clip $H/inspire_supertrack_oakink_a01002.webp 0 130 0 600 450 --clip $H/inspire_supermimic_mustard_bottle.webp 0 180 90 506 380 \\
      --speed 2.5 --clip $H/inspire_supermimic_tea.webp 0 130 40 640 480 \\
      --block "Adroit hand" 2 2 --speed 0.5 --clip $M/adroit_door/policy.webp 0 66 62 516 387 \\
      --clip $M/adroit_suite/v2/pen.webp 0 60 64 480 360 --clip $M/adroit_suite/v2/hammer.webp 1 20 62 515 386 \\
      --clip $M/adroit_suite/v2/relocate.webp 0 0 62 516 387 \\
      --block "Wuji piano" 2 2 --speed 1 --clip $M/wuji_piano/ode.webp 1 60 55 540 201 1 2 \\
      --clip $M/wuji_piano/ode.webp 5.5 60 55 540 201 1 2 \\
      --block "Multi-body contact" 1 1 244 388 --clip $M/multibody/teaser_dominoes.webp 0 0 0 488 776 \\
      --block Manipulation 2 2 --speed 1 --clip $M/robomimic/lift_st.webp 0 140 14 372 279 \\
      --speed 1.5 --clip $M/robomimic/square_st.webp 0 140 14 372 279 --speed 1 \\
      --clip $M/robomimic/transport_st.webp 3 0 68 640 238 1 2 \\
      --block "mbrl-lib planning" 1 2 --clip $M/mbrl/grid.webp 0 0 24 371 278 --clip $M/mbrl/grid.webp 0 410 24 371 278 \\
      --block "Racing quadrotor" 5 2 --speed 1 --clip $M/quadrotor/race_track.webp 0 140 40 640 480 2 2 \\
      --clip $M/quadrotor/lemniscate.webp 0 140 40 640 480 2 2 --clip $M/quadrotor/ellipse.webp 0 140 40 640 480 \\
      --clip $M/quadrotor/grid.webp 0 773 392 240 180 \\
      --block "Stick insect tracking" 3 2 --clip $M/animals/stick_st.webp 0 8 40 592 296 2 3 \\
      --block "Deformable interaction" 8 2 --speed 1 --clip $M/nedo/grasp_soft_nedo.webp 0 52 0 588 442 2 2 \\
      --clip $M/nedo/grasp_cloth_nedo.webp 0 52 8 588 442 2 2 --clip $M/nedo/franka_nedo.webp 0 44 4 592 445 2 2 \\
      --clip $M/nedo/two_layers_nedo.webp 0 44 5 592 445 2 2 \\
      --block "H1 walking" 2 2 --clip $M/h1/walk_sm.webp 0 130 20 404 304 2 2 \\
      --block "XHand and apple" 3 2 --clip $H/xhand_supermimic_apple.webp 0 60 95 800 400 2 3 \\
      --block "Piloted flights" 1 2 --clip $M/quadrotor/grid.webp 0 125 392 240 180 \\
      --clip $M/quadrotor/grid.webp 0 449 392 240 180 \\
      --block "Block pushing, planned" 2 2 --speed 1 --clip $M/multibody/grid.webp 0 340 292 292 219 2 2
The documentation home page keeps the first three rows and closes with the two planning blocks.
It has twenty-one blocks in seven rows. Use the same M and H as above.
  python tools/make_grid.py $M/home.webp --light --mark --columns 4 --row_blocks 3 3 4 2 3 2 4 \\
      --tile 256 192 --seconds 6 --quality 26 --max_mb 15.5 \\
      --block "G1 partner dance" 2 1 420 388 --clip $M/partner_dance/grid.webp 0 202 292 239 221 \\
      --clip $M/partner_dance/grid.webp 0 526 292 239 221 \\
      --block "Wuji cube rotation" 1 1 492 388 --speed 1.25 --clip $M/wuji_reorientation/reorientation.webp 0 561 0 558 440 \\
      --block "ALOHA cube transfer" 1 1 744 388 --speed 1.425 --clip $M/aloha/transfer_cube_st.webp 0 40 36 560 292 \\
      --speed 1 \\
      --block "PMM locomotion · start and sprint" 1 1 692 388 --clip $M/pmm/teaser_start.webp 0 0 0 1384 776 \\
      --block "PMM locomotion · cuts and reversal" 1 1 692 388 --clip $M/pmm/teaser_cuts.webp 0 0 0 1384 776 \\
      --block "PMM locomotion · sprint and stop" 1 1 692 388 --clip $M/pmm/teaser_stop.webp 0 0 0 1384 776 \\
      --block "LAFAN1 tracking" 3 2 --clip $M/final/dance1_subject2.webp 2.33 40 0 281 211 \\
      --clip $M/final/fight1_subject2.webp 3.42 93 13 245 184 --clip $M/final/jumps1_subject1.webp 2 70 20 248 186 \\
      --clip $M/final/fallAndGetUp2_subject2.webp 1.17 55 34 267 200 --clip $M/final/sprint1_subject2.webp 1.5 61 26 260 195 \\
      --clip $M/final/fightAndSports1_subject1.webp 0.5 110 12 271 203 \\
      --block "H1 tracking" 1 2 --clip $M/h1/run_st.webp 0 130 30 373 280 --clip $M/h1/dance_sm.webp 0 112 30 373 280 \\
      --block "G1 boxing" 2 2 --clip $M/boxing/selections_1566.webp 2 2 56 645 484 2 2 \\
      --block Muscles 2 2 --clip $M/musclevae/policies/walk.webp 0.5 0 44 800 298 1 2 \\
      --clip $M/musclevae/policies/run.webp 0.5 0 44 800 298 1 2 \\
      --block "Human-object interaction" 6 2 --speed 1.5 --clip $M/hoi/policies/move_suitcase.webp 0 66 8 268 201 \\
      --clip $M/hoi/policies/carry_box_over_shoulder.webp 0 36 21 268 201 --clip $M/hoi/policies/carry_and_place_bread_box.webp 0 30 22 268 201 \\
      --clip $M/hoi/policies/move_foam.webp 0 66 8 268 201 --clip $M/hoi/policies/move_stool-climb.webp 0 66 8 268 201 \\
      --clip $M/hoi/policies/push_box.webp 0 39 0 296 222 --clip $M/hoi/policies/push_door-hand.webp 0 30 17 268 201 \\
      --clip $M/hoi/policies/open_door-feet.webp 0 62 17 268 201 --clip $M/hoi/policies/open_foldchair-sit.webp 0 36 17 268 201 \\
      --clip $M/hoi/policies/roll_ball-hand.webp 0 66 8 268 201 --clip $M/hoi/policies/topple_wood_board_and_cross.webp 0 32 20 268 201 \\
      --clip $M/hoi/policies/truman.webp 0 44 0 268 201 \\
      --block Manipulation 2 2 --speed 1 --clip $M/robomimic/lift_st.webp 0 140 14 372 279 \\
      --speed 1.5 --clip $M/robomimic/square_st.webp 0 140 14 372 279 --speed 1 \\
      --clip $M/robomimic/transport_st.webp 3 0 68 640 238 1 2 \\
      --block XHand 3 2 --clip $H/xhand_supertrack_oakink_a01002.webp 0 150 20 560 420 \\
      --clip $H/xhand_supertrack_can.webp 0 190 90 480 360 --clip $H/xhand_supertrack_mustard_bottle.webp 0 195 85 480 360 \\
      --clip $H/xhand_supertrack_mug.webp 0 185 85 480 360 --speed 2 --clip $H/xhand_supertrack_pour_tube.webp 0 150 100 533 400 \\
      --speed 2.5 --clip $H/xhand_supertrack_tea.webp 0 120 28 653 490 \\
      --block "Allegro hand" 3 2 --speed 1 --clip $H/allegro_supertrack_apple.webp 0 146 7 564 423 \\
      --clip $H/allegro_supertrack_oakink_a01002.webp 0 97 0 560 420 --clip $H/allegro_supertrack_can.webp 0 140 10 600 450 \\
      --clip $H/allegro_supertrack_mustard_bottle.webp 0 150 0 600 450 --clip $H/allegro_supermimic_mug.webp 0 130 0 600 450 \\
      --speed 2.5 --clip $H/allegro_supertrack_tea.webp 0 150 80 560 420 \\
      --block "Inspire hand" 2 2 --speed 1 --clip $H/inspire_supertrack_apple.webp 0 200 90 480 360 \\
      --clip $H/inspire_supertrack_oakink_a01002.webp 0 130 0 600 450 --clip $H/inspire_supermimic_mustard_bottle.webp 0 180 90 506 380 \\
      --speed 2.5 --clip $H/inspire_supermimic_tea.webp 0 130 40 640 480 \\
      --block "Racing quadrotor" 5 2 --speed 1 --clip $M/quadrotor/race_track.webp 0 140 40 640 480 2 2 \\
      --clip $M/quadrotor/lemniscate.webp 0 140 40 640 480 2 2 --clip $M/quadrotor/ellipse.webp 0 140 40 640 480 \\
      --clip $M/quadrotor/grid.webp 0 773 392 240 180 \\
      --block "Stick insect tracking" 3 2 --clip $M/animals/stick_st.webp 0 8 40 592 296 2 3 \\
      --block "Adroit hand" 2 2 --speed 0.5 --clip $M/adroit_door/policy.webp 0 66 62 516 387 \\
      --clip $M/adroit_suite/v2/pen.webp 0 60 64 480 360 --clip $M/adroit_suite/v2/hammer.webp 1 20 62 515 386 \\
      --clip $M/adroit_suite/v2/relocate.webp 0 0 62 516 387 \\
      --block "Wuji piano" 2 2 --speed 1 --clip $M/wuji_piano/ode.webp 1 60 55 540 201 1 2 \\
      --clip $M/wuji_piano/ode.webp 5.5 60 55 540 201 1 2 \\
      --block "RoboKit planning" 2 2 --speed 1 --clip $M/robokit/g1_carry.webp 0.2 375 100 343 520 2 1 \\
      --clip $M/robokit/g1_climb.webp 1 245 0 412 624 2 1 \\
      --block "World-model planning" 2 2 --clip $M/robokit/go2_jump.webp 1 150 80 640 480 \\
      --clip $M/mbrl/grid.webp 0 0 24 371 278 --clip $M/mbrl/grid.webp 0 410 24 371 278 \\
      --clip $M/multibody/grid.webp 0 340 292 292 219
"""

import argparse
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"  # the hand-object grid's names
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"  # tools/render.py's label font: the teaser's names and mark
DARK = {"back": (17, 18, 22), "ink": (214, 217, 224)}  # the hand-object grid's margins and names
LIGHT = {"back": (255, 255, 255), "ink": (28, 30, 34)}  # the teaser's
MARK_INK = (150, 152, 158)
KMAX = 10  # frames between WebP key frames at most
EPS = 1e-3  # s: WebP durations are whole milliseconds


def source_size(path: str) -> tuple[int, int]:
    """A clip's frame size in pixels."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if path.lower().endswith(".webp"):
        with Image.open(path) as im:
            return im.size
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.split(",")  # fmt: skip
    return int(out[0]), int(out[1])


def clip_frames(
    path: str, start: float, box: tuple[int, int, int, int] | None, size: tuple[int, int], fps: float, limit: int | None, speed: float = 1.0
) -> np.ndarray:
    """(T, h, w, 3) uint8: the clip at its times start + k * speed / fps up to its end (T at most ``limit``), the box (x, y, w, h)
    of each frame or the whole frame, scaled to ``size``. A WebP frame is the one on screen at that time."""
    if path.lower().endswith(".webp"):
        out, end = [], 0.0
        with Image.open(path) as im:
            for i in range(getattr(im, "n_frames", 1)):
                if limit is not None and len(out) == limit:
                    break
                im.seek(i)
                im.load()  # Pillow sets a WebP frame's duration on loading it
                end += im.info["duration"] / 1000.0
                tile = None
                while (limit is None or len(out) < limit) and start + len(out) * speed / fps + EPS < end:
                    if tile is None:
                        frame = im.convert("RGB") if box is None else im.convert("RGB").crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
                        tile = np.asarray(frame.resize(size, Image.LANCZOS))
                    out.append(tile)
        if not out:
            raise ValueError(f"{path}: no frame from {start} s (the clip lasts {end:.2f} s)")
        return np.stack(out)
    crop = "" if box is None else f",crop={box[2]}:{box[3]}:{box[0]}:{box[1]}"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start}", "-i", path, *(["-frames:v", str(limit)] if limit else []),
           "-vf", f"{'' if speed == 1 else f'setpts=PTS/{speed:g},'}fps={fps:g}{crop},scale={size[0]}:{size[1]}:flags=lanczos",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (size[0] * size[1] * 3)
    if not n:
        raise ValueError(f"{path}: no frame from {start} s")
    return np.frombuffer(raw, np.uint8)[: n * size[0] * size[1] * 3].reshape(n, size[1], size[0], 3)


class InOrder(argparse.Action):
    """Keeps --block, --speed and --clip in the order given: a block's tiles are the clips that follow it, as are a speed's."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.items = [*(getattr(namespace, "items", None) or []), (self.dest, values)]


def place_blocks(blocks, tiles, gap, block_gap, per_row, band):
    """The block layout: (W, H, each tile's (x, y, w, h), each block's name and centre in its band). Blocks of COLS x ROWS cells
    of their size fill rows of ``per_row`` (a list: the blocks of each row), each row centred; every block must be equally tall.
    A block's tiles take the first cells where they fit, row by row, spanning ROWS x COLS cells each, and must cover its cells
    exactly."""
    sizes = [(c * cw + (c - 1) * gap, r * ch + (r - 1) * gap) for _, c, r, _, (cw, ch) in blocks]
    bh = sizes[0][1]
    if any(h != bh for _, h in sizes):
        raise ValueError(f"--block: every block must be equally tall (ROWS x H and the gaps), not {sorted({h for _, h in sizes})}")
    if isinstance(per_row, int):
        rows_of = [range(i, min(i + per_row, len(blocks))) for i in range(0, len(blocks), per_row)]
    else:  # --row_blocks
        ends = np.cumsum(per_row).tolist()
        rows_of = [range(e - k, e) for k, e in zip(per_row, ends)]
    widths = [sum(sizes[b][0] for b in row) + (len(row) - 1) * block_gap for row in rows_of]
    W, H = max(widths), len(rows_of) * (band + bh + block_gap) - block_gap
    places, names = [None] * len(tiles), []
    for r, row in enumerate(rows_of):
        x0, y0 = (W - widths[r]) // 2, r * (band + bh + block_gap) + band
        for b in row:
            name, cols, rows, members, (cw, ch) = blocks[b]
            names.append((name, (x0 + sizes[b][0] / 2, y0 - band / 2)))
            free = np.ones((rows, cols), bool)
            for i in members:
                rs, cs = tiles[i][3]
                spot = next(((y, x) for y in range(rows - rs + 1) for x in range(cols - cs + 1) if free[y : y + rs, x : x + cs].all()), None)
                if spot is None:
                    raise ValueError(f"--block {name!r}: no {rs} x {cs} cells left for {tiles[i][0]}")
                y, x = spot
                free[y : y + rs, x : x + cs] = False
                places[i] = (x0 + x * (cw + gap), y0 + y * (ch + gap), cs * cw + (cs - 1) * gap, rs * ch + (rs - 1) * gap)
            if free.any():
                raise ValueError(f"--block {name!r}: its tiles leave {int(free.sum())} of its {rows * cols} cells empty")
            x0 += sizes[b][0] + block_gap
    return W, H, places, names


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", help="the grid, an animated .webp")
    p.add_argument("--clip", nargs="+", action=InOrder, required=True, metavar="ARG",
                   help="a tile, in order: PATH, or PATH START, or PATH START X Y W H (the box in the clip's pixels); in a block also "
                        "PATH START X Y W H ROWS COLS, the cells it spans")  # fmt: skip
    p.add_argument("--block", nargs="+", action=InOrder, metavar="ARG",
                   help="NAME COLS ROWS [W H]: a block of COLS x ROWS cells of --tile (or W x H), its NAME above it; "
                        "the clips that follow fill it")  # fmt: skip
    p.add_argument("--speed", type=float, action=InOrder, metavar="F",
                   help="the clips that follow play F times as fast (default 1; 0.5 is half speed)")  # fmt: skip
    p.add_argument("--columns", type=int, required=True, help="tiles per row, or with --block blocks per row")
    p.add_argument("--row_blocks", type=int, nargs="+", default=None, metavar="N",
                   help="with --block: the blocks of each row, in order, instead of rows of --columns")  # fmt: skip
    p.add_argument("--block_gap", type=int, default=16, help="pixels between blocks")
    p.add_argument("--tile", type=int, nargs=2, default=(320, 180), metavar=("W", "H"), help="a tile's size in pixels")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--output_width", type=int, help="fit a light block grid to this width before decoding its tiles")
    p.add_argument("--seconds", type=float, default=None, help="the loop's length before --hold; default: the longest clip from its start")
    p.add_argument("--hold", type=float, default=0.0, help="seconds all tiles hold their last frames before the loop restarts")
    p.add_argument("--col_labels", nargs="+", default=None, help="one per column, above the grid")
    p.add_argument("--row_labels", nargs="+", default=None, help='one per row, at its left ("\\n" breaks a line)')
    p.add_argument("--names", nargs="+", default=None, help="one per tile, above it")
    p.add_argument("--light", action="store_true", help="the teaser's look: white margins and gaps, bold names that grow with the tile")
    p.add_argument("--mark", action="store_true", help="the NDM Gym mark once, at the right end of the top band")
    p.add_argument("--gap", type=int, default=4, help="pixels between tiles, in the margins' colour")
    p.add_argument("--quality", type=int, default=70, help="WebP quality (lossy), 0-100")
    p.add_argument("--max_mb", type=float, default=5.0, help="the largest file allowed")
    a = p.parse_args()
    tiles, blocks, speed = [], [], 1.0  # tiles: (path, start, box, (rows, cols) spanned, speed); blocks: [name, cols, rows, its tiles]
    for kind, v in a.items:
        if kind == "speed":
            if not v > 0:
                p.error(f"--speed {v:g}: give a factor above 0")
            speed = v
            continue
        if kind == "block":
            if len(v) not in (3, 5):
                p.error(f"--block {' '.join(v)}: give NAME COLS ROWS, or NAME COLS ROWS W H")
            blocks.append((v[0], int(v[1]), int(v[2]), [], (int(v[3]), int(v[4])) if len(v) == 5 else tuple(a.tile)))
            continue
        if len(v) not in (1, 2, 6, 8) or (len(v) == 8 and not blocks):
            p.error(f"--clip {' '.join(v)}: give PATH, PATH START or PATH START X Y W H, and in a block ROWS COLS after the box")
        if any(k == "block" for k, _ in a.items) and not blocks:
            p.error(f"--clip {v[0]}: before the first --block")
        if blocks:
            blocks[-1][3].append(len(tiles))
        tiles.append((v[0], float(v[1]) if len(v) > 1 else 0.0, tuple(int(x) for x in v[2:6]) if len(v) >= 6 else None,
                      (int(v[6]), int(v[7])) if len(v) == 8 else (1, 1), speed))  # fmt: skip
    n, C, (tw, th) = len(tiles), a.columns, a.tile
    R = math.ceil(n / C)
    if blocks and (a.col_labels or a.row_labels or a.names):
        p.error("--col_labels, --row_labels and --names label a grid without blocks; a block carries its name")
    if a.col_labels is not None and (len(a.col_labels) != C or n != R * C):
        p.error(f"--col_labels: {len(a.col_labels)} names for {C} columns, which {n} tiles must fill")
    if a.row_labels is not None and len(a.row_labels) != R:
        p.error(f"--row_labels: {len(a.row_labels)} names for {R} rows")
    if a.names is not None and (len(a.names) != n or a.col_labels is not None):
        p.error(f"--names: {len(a.names)} names for {n} tiles, and not with --col_labels")
    if a.row_blocks is not None and (not blocks or min(a.row_blocks) < 1 or sum(a.row_blocks) != len(blocks)):
        p.error(f"--row_blocks {' '.join(map(str, a.row_blocks))}: blocks per row, with --block, adding up to its {len(blocks)} blocks")
    if a.mark and a.names is None and a.col_labels is None and not blocks:
        p.error("--mark goes in the band of names above the tiles: give --names, --col_labels or --block")
    look = LIGHT if a.light else DARK
    labels = [t.replace("\\n", "\n") for t in a.row_labels or ()]
    s = ((blocks[0][2] * blocks[0][4][1] + (blocks[0][2] - 1) * a.gap) if blocks else th) / 225 if a.light else 1.0  # grow with a block or tile
    font = ImageFont.truetype(BOLD, round(15 * s)) if a.light else ImageFont.truetype(FONT, 13)
    if blocks:
        band = round(30 * s) if a.light else 24
        W, H, places, top = place_blocks(blocks, tiles, a.gap, a.block_gap, a.row_blocks or C, band)
        left, row_y = 0, []
    else:
        band = (round(30 * s) if a.light else 24) if (a.names or a.col_labels) else 0
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        left = max(probe.multiline_textbbox((0, 0), t, font=font, spacing=3)[2] for t in labels) + 24 if labels else 0
        step = th + a.gap + (band if a.names else 0)  # from one row's top to the next one's: each row has its band with --names
        row_y = [band + r * step for r in range(R)]
        counts = [min(C, n - r * C) for r in range(R)]
        row_x = [left + (C - k) * (tw + a.gap) // 2 for k in counts]  # a shorter row centred
        W, H = left + C * tw + (C - 1) * a.gap, row_y[-1] + th
        places = [(row_x[i // C] + (i % C) * (tw + a.gap), row_y[i // C], tw, th) for i in range(n)]
        top = [(t, (left + j * (tw + a.gap) + tw / 2, band / 2)) for j, t in enumerate(a.col_labels or ())]
        top += [(t, (row_x[i // C] + (i % C) * (tw + a.gap) + tw / 2, row_y[i // C] - band / 2)) for i, t in enumerate(a.names or ())]
    if a.output_width is not None:
        if not (blocks and a.light and 0 < a.output_width <= W):
            p.error("--output_width needs a light block grid and a positive width no larger than the grid")
        scale = a.output_width / W
        # Round shared edges once so the gaps stay uniform across the row.
        places = [(round(x * scale), round(y * scale), round((x + w) * scale) - round(x * scale), round((y + h) * scale) - round(y * scale))
                  for x, y, w, h in places]  # fmt: skip
        if any(min(w, h) < 1 for _, _, w, h in places):
            p.error("--output_width leaves an empty tile")
        top = [(name, (x * scale, y * scale)) for name, (x, y) in top]
        W, H, band, s = a.output_width, round(H * scale), round(band * scale), s * scale
        if round((11 if a.mark else 15) * s) < 1:
            p.error("--output_width leaves no room for the labels")
        font = ImageFont.truetype(BOLD, round(15 * s))
    for (path, start, box, _, _), (_, _, pw, ph) in zip(tiles, places):
        w, h = source_size(path)
        if box is not None and (box[0] < 0 or box[1] < 0 or box[0] + box[2] > w or box[1] + box[3] > h):
            raise ValueError(f"{path}: the box {box} leaves its {w} x {h} frame")
        bw, bh = (w, h) if box is None else box[2:]
        if abs(bw * ph / (bh * pw) - 1) > 0.02:
            raise ValueError(f"{path}: {'the box' if box else 'the frame'} {bw} x {bh} is not of the tile's aspect {pw} x {ph}")
    limit = None if a.seconds is None else round(a.seconds * a.fps)
    frames = [clip_frames(path, start, box, (pw, ph), a.fps, limit, speed) for (path, start, box, _, speed), (_, _, pw, ph) in zip(tiles, places)]
    length = max(len(f) for f in frames) if limit is None else limit
    for (path, start, _, _, speed), f in zip(tiles, frames):
        held = f", its last frame held for {(length - len(f)) / a.fps:.2f} s" if len(f) < length else ""
        print(f"{path}: {len(f)} frames from {start:g} s{'' if speed == 1 else f' at {speed:g} times the speed'}{held}")
    back = Image.new("RGB", (W, H), look["back"])
    draw = ImageDraw.Draw(back)
    for t, xy in top:
        draw.text(xy, t, fill=look["ink"], font=font, anchor="mm")
    for r, t in enumerate(labels):
        draw.multiline_text((left / 2, row_y[r] + th / 2), t, fill=look["ink"], font=font, anchor="mm", align="center", spacing=3)
    if a.mark:  # tools/render.py's mark, in the teaser's grey, clear of the names in the top band
        small = ImageFont.truetype(BOLD, round(11 * s))
        x0 = draw.textbbox((W - 6, band / 2), "NDM Gym", font=small, anchor="rm")[0]
        for t, xy in top[: a.row_blocks[0] if a.row_blocks else C]:  # the top row's names
            if draw.textbbox(xy, t, font=font, anchor="mm")[2] + 8 > x0:
                raise ValueError(f"the mark would touch the name {t!r} in the top band: shorten it, or put a shorter name last in the top row")
        draw.text((W - 6, band / 2), "NDM Gym", fill=MARK_INK, font=small, anchor="rm")
    canvas, out = np.asarray(back).copy(), []
    for k in range(length + round(a.hold * a.fps)):
        for (x, y, pw, ph), f in zip(places, frames):
            canvas[y : y + ph, x : x + pw] = f[min(k, len(f) - 1)]
        out.append(Image.fromarray(canvas.copy()))
    ms = np.round(np.arange(len(out) + 1) * 1000.0 / a.fps)  # whole ms that add up to the frames' times
    tmp = a.out + ".tmp.webp"
    out[0].save(tmp, save_all=True, append_images=out[1:], duration=np.diff(ms).astype(int).tolist(), loop=0, lossless=False,
                quality=a.quality, method=6, kmin=KMAX - 1, kmax=KMAX)  # fmt: skip
    mb = os.path.getsize(tmp) / 1e6
    if mb > a.max_mb:
        os.remove(tmp)
        raise ValueError(f"{a.out}: {mb:.2f} MB at quality {a.quality}, above --max_mb {a.max_mb}: lower --quality, --fps or --tile")
    os.replace(tmp, a.out)
    shape = f"{len(blocks)} blocks of {blocks[0][1]} x {blocks[0][2]} cells" if blocks else f"{R} x {C} tiles"  # the first block's
    print(f"{a.out}: {shape} of {tw} x {th}, {len(out)} frames at {a.fps:g} fps ({len(out) / a.fps:.2f} s), {W} x {H}, {mb:.2f} MB")


if __name__ == "__main__":
    main()
