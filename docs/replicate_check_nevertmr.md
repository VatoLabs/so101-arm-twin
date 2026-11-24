# Replicate check on the public same-arm pair (nevertmr), 24 Nov 2026

Question: does `so101-arm-twin replicate` reproduce the repeatability unit's finding on the one public same-arm pair?
Verdict: yes. Given the same datasets as Hub ids, the kit picks the same episodes and gives the same numbers to the
last printed digit.

## Data

- A: `nevertmr/so101_coffee_subtask` (created 30 Jul 2026, 431 episodes). B: `nevertmr/so101_coffee_rollouts`
  (10 Aug 2026, 184 episodes, name says policy rollouts). LeRobot v3.0, `robot_type` so_follower, 30 fps.
- Read from the local cache, no download (`--offline`, `HF_HUB_OFFLINE=1`). Menagerie at the pinned commit f3b6013.
- Defaults: `--amount 60`, split seed and bootstrap seed as in the unit. `nice -n 10`, `--threads 6`. About 1 minute
  per run.

## Numbers side by side

Ratios are moving tip RMS over pid5 (the kit calls pid5 "generic"), 95 % episode bootstrap, seed 0.

| | repeatability unit | kit, Hub ids | kit, local folders |
|---|---|---|---|
| held-out episodes A / B | 20 / 20 | 20 / 20 (same episodes) | 20 / 20 (other episodes) |
| fit on A, scored on B | 1.547 [1.383, 1.779] | 1.547 [1.383, 1.779] | 1.310 [1.118, 1.512] |
| fit on B, scored on A | 0.670 [0.601, 0.725] | 0.670 [0.601, 0.725] | 0.749 [0.690, 0.792] |
| B held-out tip mm: pid5 / fit A / fit B | 13.65 / 21.11 / 11.14 | 13.65 / 21.11 / 11.14 | 10.52 / 13.78 / 8.68 |
| A held-out tip mm: pid5 / fit A / fit B | 8.95 / 7.08 / 5.99 | 8.95 / 7.08 / 5.99 | 9.39 / 5.99 / 7.04 |
| retained gain, fit A on B | -2.98 | -2.98 | -1.77 |
| fit A over generic set G, on B | 1.339 [1.175, 1.634] | not computed | not computed |
| reading | A on B worse, B on A better | hurts / helps | hurts / helps |

Why the columns differ:
- Kit, Hub ids vs the unit: no gap. Episode rules (A: 429 clean, 1 torque_off, 1 past envelope; B: 181 clean,
  1 frame_jump, 1 stall, 1 past envelope), held-out sets, stall sets and the 60 s fit episodes are identical, because
  both seed the split from the Hub id with the same rule.
- Kit, local folders: a local folder is keyed `local/A`, `local/B` (no name or path), so the seeded split draws
  different held-out and fit episodes. This is by design. The finding holds in direction and in its "hurts / helps"
  reading on this second draw; the size moves (1.55x to 1.31x), so a single split is worth one point, not a precise
  value.
- The unit's 1.34x is against G, a leave-one-arm-out generic set from the other public arms. The kit compares only
  with stock Menagerie and pid5, so it has no G column. Not a defect: the kit's users have no other-arm sets.

## Privacy check

- `result.json` and `summary.md` of both runs (no `--share-names`): 0 hits for the owner name, the dataset names, the
  user name or `/home/`. The kit's own pre-write check also passed. The `work/` folders do name the datasets, as
  documented (they stay local).
- Gap found and fixed (commit 1fa2e79): with a local folder named `owner__name` (the layout of this cache and of the
  kit's own cache) or `datasets--owner--name` (the Hugging Face hub cache), the check knew only the whole folder
  name, so the owner name alone (for example in a `--task` note) would have passed. It now also blocks the pieces.
  New test `test_private_owner_inside_cache_folder_name`. The numbers are unchanged; nothing else in the kit needed
  a change: `so_follower`, the v3.0 layout and the cache folder layout all worked on real data.

## Limits

One arm, one pair, and B is probably policy output, not teleoperation (inference from the name, not checked here).
This check shows the kit computes the unit's numbers; it adds no new evidence about arms.
