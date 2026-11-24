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
motion in its fit split), and `--amount primary` on up to 10 minutes (at least one). `--menagerie`, `--cache`, `--threads` and `--offline` work as for `fit`
(see the README). On first use the tool downloads the pinned MuJoCo Menagerie SO-101 model.

What it does, for each dataset: the same gates, episode rules and seeded fit / held-out split as `fit`, then a fit
on the first minute of moving data of the fit split. Then every fit is replayed on every dataset's held-out
episodes next to stock Menagerie and the generic set (pid5). In our test on two small synthetic datasets with 8
threads the whole run took about 25 s.

## Output

`runs/replicate/` then holds:

| file | content | share it? |
|---|---|---|
| `result.json` | every number below, the fitted values, per-episode error sums, versions and settings | yes |
| `summary.md` | the tables below | yes |
| `work/A/`, `work/B/`, ... | the usual `fit` files per dataset (selection, fit, model, score) | no, they hold dataset ids |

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

- `tip mm`: that error for stock Menagerie, the generic set and each fit.
- `x generic [95 % CI]`: the model's error divided by the generic set's, with a 95 % interval from resampling
  held-out episodes (5,000 draws, seed 0). Below 1 means better than the generic set.
- `fit / own fit`: a fit from another dataset divided by the dataset's own fit. Near 1 means the other fit is as
  good as fitting this dataset itself.
- `share of own gain kept`: how much of the own fit's improvement over the generic set the other fit keeps
  (1 = all of it, 0 = none, below 0 = worse than the generic set).
- `reading`: `helps` if the whole interval of `fit / generic` is below 1, `hurts` if it is above 1, `unclear` if it
  spans 1.

How to read your result: if fits from other days and tasks keep most of the own fit's gain, that is a point for
"the fit describes the arm". If they hurt, the fit learned the motion of its own dataset. One arm is one point
either way. With only 3 held-out episodes the intervals are wide. `NOT VALID` means a dataset had too little
held-out motion (under 3 episodes or 300 moving rows) or a replay failed. Then record more and run again.

## Share your result

Once the repository is public, open a GitHub issue on it with a title such as "Replication: 3 sessions, 12 V".
Paste `summary.md` into the issue and attach `result.json`. Add anything you know that the data does not hold:
how the sessions differed, servo variant, recalibration, wear or repairs. Nothing is sent anywhere by the kit.
Sharing is up to you.
