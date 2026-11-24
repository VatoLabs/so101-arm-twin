# Replicate on your own arm

The open question: when this tool fits a model to one SO-101 arm, does the fit describe the arm, or only the
dataset it was fitted on (that task, that day, that motion)? Within one dataset the per-arm fit beat the generic
set on every public arm we tried. Across sessions we only had two arms with more than one usable dataset, and there
a one-minute fit did not reliably carry from one session to another. Two arms cannot settle it. Many arms can.

If you have an SO-101 follower, you can add one data point. The kit below is passive: it reads datasets you have
already recorded and moves nothing. It never opens a serial port and contains no code that commands an arm.
An active protocol (a fixed set of motions run on your arm) may come later; it is not part of this kit.

## What to record

Two or more LeRobot datasets from the same follower arm, recorded with your usual teleoperation
(`lerobot-record` with a leader arm). Best: two sessions on different days. Better still: add a third session
that changes only the task, so day and task can be told apart. For example:

| label | day | task |
|---|---|---|
| A | day 1 | task 1 |
| B | day 1 | task 2 |
| C | a later day | task 1 |

Per session:

- About 10 episodes of about 20 s each, with the arm moving most of the time (about 3 minutes in all). The kit
  fits on the first minute of motion and keeps 30 % of the episodes (at least 3) aside for scoring. The report
  found that one minute of moving data was enough within a dataset.
- Use the follower's normal LeRobot calibration, and do not recalibrate between sessions.
- Motion in free space or light pick and place. Avoid pressing on the table and heavy objects. Episodes where a
  joint stalls (contact, heavy grasp) are set aside and not used for the fit.
- Cameras are optional: the kit reads joint data only.
- Write down, if you know them: supply voltage (7.4 V or 12 V servos), any payload (grams of anything held or
  mounted on the gripper, such as a wrist camera), and any servo settings you changed from LeRobot's defaults.

A recording command looks like this (ports, ids and names are yours; see LeRobot's docs for the rest):

```
lerobot-record \
    --robot.type=so101_follower --robot.port=<follower port> --robot.id=<follower id> \
    --teleop.type=so101_leader --teleop.port=<leader port> --teleop.id=<leader id> \
    --dataset.repo_id=<hf user>/so101_day1 --dataset.single_task="<task>" \
    --dataset.num_episodes=10 --dataset.episode_time_s=20 --dataset.push_to_hub=false
```

Without `--dataset.root`, LeRobot saves the dataset under `~/.cache/huggingface/lerobot/<hf user>/so101_day1`.
Datasets you already pushed to the Hugging Face Hub also work: pass their Hub id instead of a folder.

## Run the kit

```
pip install -e .
so101-arm-twin replicate \
    ~/.cache/huggingface/lerobot/<hf user>/so101_day1 \
    ~/.cache/huggingface/lerobot/<hf user>/so101_day1_task2 \
    ~/.cache/huggingface/lerobot/<hf user>/so101_day8 \
    --out runs/replicate \
    --day A=1 --day B=1 --day C=8 \
    --task A="pick and place" --task B="drawing" --task C="pick and place" \
    --payload-g A=0 --payload-g B=0 --payload-g C=0 \
    --voltage 12
```

The datasets are labelled A, B, C in the order given. `--day`, `--task`, `--payload-g` and `--voltage` are
optional and are written to the result as you give them. Use relative day numbers, not dates.

Other options: `--amount 180` fits on 3 minutes of motion instead of one (every dataset then needs 3 minutes of
motion in its fit split), and `--amount primary` on up to 10 minutes (at least one). `--splits N` sets the number of
held-out / fit splits (default 5, see below). `--menagerie`, `--cache`, `--threads` and `--offline` work as for `fit`
(see the README). On first use the tool downloads the pinned MuJoCo Menagerie SO-101 model.

What it does, for each dataset: the same gates and episode rules as `fit`, then 5 different random splits of the
clean episodes into held-out (30 %, 3 to 20 episodes) and fit episodes. On each split it fits on the first minute
of moving data of the fit episodes, then replays every fit on every dataset's held-out episodes of that split next
to stock Menagerie and the generic set (pid5). Run time grows with the number of splits: on two small synthetic
datasets with 8 threads one split took about 25 s; on the public nevertmr pair (431 and 184 episodes) 5 splits took
about 5 minutes.

### Why several splits

Which episodes land in the held-out set moves the result. On the public nevertmr pair, one split gave
fit A on B = 1.55 x generic and another gave 1.31 x, each with an episode interval that did not cover the
other's point (see `replicate_check_nevertmr.md`). With 5 splits the same pair gives 1.33, range 1.04 to 1.45,
combined interval [0.89, 1.64]. One split is one draw. The kit therefore repeats the whole
split, fit and score on several splits and reports how much the number moves.

The splits are seeded from the data itself, not from its name: from a base seed (0), the split number and a
content key (the episode count and a SHA-256 hash of every episode's timestamps, joint states and actions). The same
data passed as a Hub id or as a folder, under any folder name, gets the same splits and the same numbers. The
content key stays in `work/`; it is not written to `result.json`.

`--split-seed-from-name` brings back the old seeding, from the dataset key (the Hub id, or `local/A`, `local/B`
for folders, in the order given). Split 0 is then the split of `fit` and of the earlier single-split kit, so
`--splits 1 --split-seed-from-name` reproduces the earlier numbers exactly. Use it only to compare with them.

## Output

`runs/replicate/` then holds:

| file | content | share it? |
|---|---|---|
| `result.json` | every number below, the fitted values, per-episode error sums, versions and settings | yes |
| `summary.md` | the tables below | yes |
| `work/A/`, `work/B/`, ... | the selection per dataset, and per split (`split0/`, `split1/`, ...) the split, fit, model and score | no, they hold dataset ids |

`result.json` and `summary.md` name datasets only as A, B, C. They hold no user name, no file path and no Hub id,
unless you pass `--share-names`, which adds Hub ids (never local paths). Before writing, the kit checks both files
for your user name, your home folder, the dataset folder names and the Hub ids, and stops without writing if one
appears (for example inside a `--task` note). Servo settings are included only if your dataset has a
`robot_settings` column in its episode metadata. Stock LeRobot does not log one, so most results say "not in the
data". Read both files before you share them.

## What the numbers mean

All errors are the distance between the gripper tip of the replayed model and the logged arm, from the logged
encoder angles through the arm's forward kinematics, as RMS over moving rows (tip faster than 20 mm/s, after the
first 0.5 s) of the held-out episodes. This is the same scorer as the report. It is not a camera measurement.

Every number is computed on each split. The tables show, per number:

- `median`: the median over splits.
- `range over splits`: the lowest and highest split value. A wide range means the choice of held-out episodes
  matters as much as the arm.
- `combined 95 %`: an interval that covers both the choice of split and the choice of held-out episodes. Within
  each split the held-out episodes are resampled with replacement (5,000 draws, seed 0 on split 0 and [0, i] on
  split i) and the ratio recomputed on each draw; the draws of all splits are pooled (5 x 5,000) and the interval is
  their 2.5 and 97.5 percentiles. Pooling draws from splits that disagree widens the interval, which is the point:
  one split's interval alone understates the uncertainty.

The rows:

- `tip mm`: that error for stock Menagerie, the generic set and each fit (median, and range over splits).
- `x generic`: the model's error divided by the generic set's. Below 1 means better than the generic set.
- `fit / own fit`: a fit from another dataset divided by the dataset's own fit. Near 1 means the other fit is as
  good as fitting this dataset itself.
- `share of own gain kept`: how much of the own fit's improvement over the generic set the other fit keeps
  (1 = all of it, 0 = none, below 0 = worse than the generic set).
- `reading`: `helps` if the whole combined interval of `fit / generic` is below 1, `hurts` if it is above 1,
  `unclear` if it spans 1. `readings per split` counts the same reading made on each split's own interval.
- `Fit / generic on each split`: every split's value with its own 95 % episode interval.

`result.json` keeps everything per split under `splits` (fits, per-episode error sums, every ratio with its interval),
and the summaries under `scores` and `pairs` (`median`, `range`, `combined`, `per_split`). Its `schema` is 2; the
single-split kit wrote 1.

How to read your result: if fits from other days and tasks keep most of the own fit's gain, that is a point for
"the fit describes the arm". If they hurt, the fit learned the motion of its own dataset. One arm is one point
either way. With only 3 held-out episodes the intervals are wide. `NOT VALID` means a dataset had too little
held-out motion (under 3 episodes or 300 moving rows) or a replay failed. Then record more and run again.

## Share your result

Once the repository is public, open a GitHub issue on it with a title such as "Replication: 3 sessions, 12 V".
Paste `summary.md` into the issue and attach `result.json`. Add anything you know that the data does not hold:
how the sessions differed, servo variant, recalibration, wear or repairs. Nothing is sent anywhere by the kit.
Sharing is up to you.
