# so101-arm-twin

<p align="center"><img src="docs/img/so101_twin.jpg" alt="SO-101 arm replayed in MuJoCo" width="100%"></p>

On 10 public SO-101 arms, the fitted twin put the simulated gripper tip 5.2 mm from the logged one on held-out
episodes, against 14.2 mm for the generic set and 27.2 mm for stock Menagerie. It was better than the generic set
on 10 of 10 arms ([results](#results-on-10-public-arms)).

Fit a MuJoCo model of the SO-101 arm to one real arm, using only a public LeRobot dataset recorded on that arm.
The tool fits six servo parameters per joint (gain, speed limit, torque limit, damping, friction, rotor inertia), starting from a generic set called pid5.
It then replays held-out episodes and reports how far the simulated gripper tip is from the logged one, for stock
Menagerie, the generic set and the fitted set.

It reads joint data only. It never opens a serial port and never moves a robot.

The study behind it, including 26 public arms and a pre-registered blind test on a real arm, is in the report
[Simulating a $150 robot arm](https://vatolabs.com/sysid-report).

## Install

Python 3.10 or newer (tested on 3.12, Linux).

```
git clone https://github.com/VatoLabs/so101-arm-twin
cd so101-arm-twin
pip install -e .
```

Dependencies and their minimum versions are in `pyproject.toml`. The minimums are the versions the tool was
tested with (MuJoCo 3.17.0). Older versions may work but were not tried.

The arm model itself comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(`robotstudio_so101`, Apache-2.0). It is not shipped here. On first use the tool downloads the pinned Menagerie
commit `f3b6013` into `~/.cache/so101-arm-twin/_menagerie`. If you already have a copy, pass
`--menagerie path/to/robotstudio_so101`.

## Worked example

```
so101-arm-twin fit ewinchell07/so101-spinning-table-all --out runs/ewinchell07
```

This downloads the dataset's metadata and joint data (1.6 MB, no videos), filters the episodes, sets 20 episodes
aside, fits on the rest and scores the 20. The fit step took 89 s on 8 threads. Output (progress lines left out):

```
ewinchell07/so101-spinning-table-all: 69 episodes, units degrees, 30 fps; by rule {'clean': 69}; held-out 20, fit split 325 s moving
fit primary: 49 episodes, 325 s moving, cost 2.362e-04 -> 3.733e-05, 89 s, at bound: none
  parameters runs/ewinchell07/fit_primary.json
  model      runs/ewinchell07/model_primary/scene.xml

ewinchell07/so101-spinning-table-all: held-out moving tip RMS, 20 episodes, 3803 moving rows
  real arm lag behind its goal: 122 ms
  stock Menagerie        22.16 mm   lag 24 ms
  generic (pid5)          7.22 mm   lag 102 ms
  fitted, primary         3.17 mm   lag 121 ms   0.439 x generic, 95 % CI [0.397, 0.494], better on 20/20 episodes
```

The output folder then holds:

| file | content |
|---|---|
| `selection.json` | every episode with the rule it failed (if any), the fit and held-out split |
| `fit_primary.json` | the fitted parameters per joint, the cost before and after, values at a bound |
| `model_primary/scene.xml` | a MuJoCo model with the fitted values, ready to load (`so101_twin.xml` is the arm alone) |
| `model_generic/scene.xml` | the same model with the generic pid5 values |
| `score.json` | held-out scores per episode and pooled |

Load the fitted model like any MJCF file:

```python
import mujoco
m = mujoco.MjModel.from_xml_path("runs/ewinchell07/model_primary/scene.xml")
```

Other commands and options:

```
so101-arm-twin fit ID --out DIR --amount 60,180,primary   # also fit on 1 and 3 minutes of moving data
so101-arm-twin score DIR                                  # score the held-out episodes again
so101-arm-twin score DIR --params loao                    # add the leave-one-arm-out generic set (the 10 arms below only)
so101-arm-twin score DIR --params my_params.json          # add any parameter file with a "per_joint" entry
```

To test whether a fit carries across days or tasks on your own arm, give two or more of your own datasets:

```
so101-arm-twin replicate path/to/dataset_day1 path/to/dataset_day2 --out runs/replicate
```

It fits each one and scores every fit on every dataset's held-out episodes. It reads logs only and moves nothing.
See [docs/replicate.md](docs/replicate.md) for what to record, what the numbers mean and how to share a result.

`--cache DIR` sets where datasets are stored (default `~/.cache/so101-arm-twin`). `--offline` uses only files
already in the cache. `--threads N` sets rollout threads and worker processes (default 8).

## What it does

1. Dataset gates. The dataset must be LeRobot format v2.1 or v3.0, an SO-101 follower by name and robot type,
   at least 20 fps and 10 episodes, with the six standard joint names. Its joint values must sit on the encoder
   tick grid (degrees or the -100..100 range). Names that suggest simulated or merged data are refused.
2. Episode rules. An episode is dropped if frames are missing or out of order, if it is off the tick grid, if a
   joint jumps faster than 450 deg/s between frames, if the arm moves or freezes in a way that says torque was
   off, if goals go past the range the follower ever reached, or if it has under 30 moving rows. Episodes where
   a joint stalls far from its goal (contact or a heavy grasp) are kept apart. They are never fitted and are
   scored as a separate group.
3. Split. Clean episodes are shuffled with a seed made from the dataset id. 30 % (at least 3, at most 20) are
   held out. The fit uses the rest, up to 600 s of moving data.
4. Fit. Per arm joint: kp, slewmax, forcerange, damping, frictionloss, armature. These are 30 factors on the
   pid5 values, bounded to 0.1x..10x. The objective is the joint angle error between replay and log. A small
   ridge term keeps values the data cannot identify at pid5. The solver is `mujoco.minimize.least_squares`.
5. Score. Each held-out episode is replayed from its first logged pose with the logged goals. The score is the
   RMS distance between simulated and logged gripper tip on moving rows (logged tip speed above 20 mm/s, after
   a 0.5 s warm-up, joints inside Menagerie's ranges). The ratio to pid5 comes with a bootstrap 95 % interval
   over episodes.

All thresholds and the split rule were fixed before any held-out score was computed. They are constants at the
top of `so101_arm_twin/rules.py`.

The generic set is in `so101_arm_twin/data/pid5.json`. The leave-one-arm-out generic sets are in
`so101_arm_twin/data/generic_loao.json`.

## Results on 10 public arms

Held-out moving tip RMS in mm. One public Hugging Face dataset per arm, from 10 different namespaces.
193 held-out episodes and 66,449 moving rows in total. Computed 22 Nov 2026 with MuJoCo 3.17.0.

| dataset (Hugging Face id) | held-out episodes | fit data, min moving | stock Menagerie | generic pid5 | fitted | fitted / pid5 [95 % CI] | leave-one-arm-out generic |
|---|---|---|---|---|---|---|---|
| `ewinchell07/so101-spinning-table-all` | 20 | 5.4 | 22.2 | 7.2 | 3.2 | 0.439 [0.397, 0.494] | 3.9 |
| `dongyoonkim/so101-eraser-90ep-wrist` | 20 | 9.5 | 16.6 | 7.6 | 3.6 | 0.480 [0.407, 0.543] | 4.0 |
| `DecisionFacts/Physical_AI_SO101_Test_Tube_Nesting_Task` | 20 | 10.4 | 36.0 | 21.3 | 6.2 | 0.293 [0.254, 0.332] | 15.8 |
| `aswinkumar99/LeRobot-SO101-task3-single-sponge-with-distractors-fixed-locations` | 19 | 6.3 | 24.5 | 8.3 | 3.4 | 0.414 [0.341, 0.508] | 4.2 |
| `geonmin-kim/SO101-lv4-3color-cube-mat-to-mat-no-human-reset-v1` | 20 | 10.1 | 24.4 | 9.2 | 5.4 | 0.583 [0.516, 0.674] | 5.4 |
| `shilpitha-03/so101_cube_in_box` | 14 | 6.3 | 15.6 | 6.9 | 4.1 | 0.601 [0.483, 0.751] | 11.7 |
| `cagataydev/so101-tic-tac-toe` | 20 | 10.0 | 21.7 | 7.5 | 5.2 | 0.697 [0.436, 0.882] | 6.0 |
| `IlyaGusev/so101_pick_gum` | 20 | 7.0 | 33.8 | 19.9 | 5.9 | 0.299 [0.244, 0.364] | 13.4 |
| `TomasAnderegg/so101_pill_sorting_v3` | 20 | 10.0 | 16.9 | 6.4 | 2.6 | 0.414 [0.376, 0.450] | 3.6 |
| `youliangtan/so101-table-cleanup` | 20 | 10.0 | 26.8 | 13.3 | 6.2 | 0.465 [0.362, 0.589] | 7.1 |
| pooled over the 10 arms | 193 | | 27.2 | 14.2 | 5.2 | 0.364 [0.336, 0.392] | 0.72 x pid5 [0.70, 0.74] |

The fitted set was better than pid5 on 10 of 10 arms and on 191 of 193 held-out episodes.
With one minute of moving fit data the pooled ratio was 0.373, with three minutes 0.370.

The last column is one generic set fitted on the other nine arms (one minute each) and scored on the arm left
out. It was better than pid5 on 9 arms and worse on one (`shilpitha-03/so101_cube_in_box`). The per-arm fit was
better than it on all 10.

The test was pre-registered: the rules, the split and the pass bar (interval below 1, and at least 7 of 10
arms better) were written down before any fit. The episode rules were amended once, before any fit or held-out
score, in two ways. The rule that dropped episodes with goals past Menagerie's joint range became a flag only,
because real followers rest past that range. Stale first readings at the start of an episode are trimmed instead
of dropping the episode.

## Limits

- This measures simulation accuracy only: how well the model predicts the recorded arm. It has not been shown
  to improve a real policy. No policy was trained or run for these numbers.
- Low-cost SO-101 arms only. Nothing here was tried on another robot.
- The leave-one-arm-out generic result was post hoc. It was run after the main result and was not
  pre-registered. Read it as exploratory.
- Held-out episodes come from the same dataset as the fit episodes: same task, same recording campaign.
  Transfer to another task, day or payload on the same arm was not tested.
- Public datasets log positions only. There is no current, voltage or load channel. So the torque limit
  (forcerange) is not identified and stays at pid5. Friction, damping, armature and kp can trade against each
  other. Treat the fitted values as a set that reproduces the motion, not as measured physical constants.
- Servo settings are not logged. The tool assumes LeRobot defaults. The fit absorbs whatever they really were.
- Unknowns that are not fitted: the offset between LeRobot zero and Menagerie zero (a few degrees), payloads
  and grasped objects (a wrist camera is modelled as 20 g, nothing else), table height (floor contacts are
  off), recorder timing.
- The gripper joint is not fitted or scored.
- One dataset per namespace was used. Two namespaces sharing one physical arm cannot be ruled out.
- Some thresholds in the episode rules have no outside source. They were chosen on the strict side and fixed
  in advance.
- The generic and fitted sets are replayed with `mujoco.rollout`, stock Menagerie with a plain `mj_step` loop.
  On the same model the two paths differ by about 4e-8 rad at this timestep. A pre-registered check asked for
  1e-9 and failed on that point. The pid5 score through `mujoco.rollout` still matched an earlier `mj_step` score
  of the same episodes to 1.4e-8 mm.
- Results were reproduced on one machine with MuJoCo 3.17.0 only.

## Tests

```
pip install -e ".[test]"
pytest
```

The replication tests replay a small synthetic arm in MuJoCo. They need Menagerie's `robotstudio_so101` folder on
disk (the tool's cache after a first run, or `SO101_MENAGERIE=path/to/robotstudio_so101`) and are skipped without it.

## Licence

MIT, see `LICENSE`. The Menagerie SO-101 model is Apache-2.0 and stays under its own licence. Model folders
written by the tool contain copies of Menagerie's meshes and its `LICENSE` file, and a header in the XML that
lists the changes.
