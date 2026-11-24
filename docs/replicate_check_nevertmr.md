# Replicate check on the public same-arm pair (nevertmr), 24 Nov 2026

Question: does `so101-arm-twin replicate` reproduce the repeatability unit's finding on the one public same-arm pair?
Verdict: yes. Given the same datasets as Hub ids, the kit picks the same episodes and gives the same numbers to the
last printed digit.

Update, same day: the single split understated the uncertainty (Hub ids and local folders drew different splits and
gave 1.55x and 1.31x). `replicate` now averages over 5 splits seeded from the data content. Hub ids and local folders
now give identical results, and "fit A on B" moves from "hurts" to "unclear": median 1.33x, range 1.04 to 1.45,
combined interval [0.89, 1.64]. See "Five splits" below. The single-split numbers further down are kept as they were.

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
  different held-out and fit episodes. This was by design in the single-split kit; since commit fe3abdb the split
  is seeded from the data content and both give the same result (see "Five splits"). The finding holds in
  direction and in its "hurts / helps" reading on this second draw; the size moves (1.55x to 1.31x), so a single
  split is worth one point, not a precise value.
- The unit's 1.34x is against G, a leave-one-arm-out generic set from the other public arms. The kit compares only
  with stock Menagerie and pid5, so it has no G column. Not a defect: the kit's users have no other-arm sets.

## Five splits (kit default since commit fe3abdb)

Same data, cache and Menagerie as above; `--threads 8`, `nice -n 10`, `HF_HUB_OFFLINE=1`, defaults otherwise
(`--splits 5`, splits seeded from the data content, base seed 0). About 5 minutes per run (10 fits).

- Hub ids and local folders: `result.json` identical apart from the `source` field (`hub` / `local`); `summary.md`
  identical. Same held-out episodes, fits and numbers on all 5 splits.
- `--splits 1 --split-seed-from-name` with Hub ids gives the unit's numbers again: 1.547 [1.383, 1.779] and
  0.670 [0.601, 0.725].

Ratios over pid5 (moving tip RMS), median over the 5 splits, range of the 5 split values, combined 95 % interval:

| | median | range over splits | combined 95 % | reading (per split) |
|---|---|---|---|---|
| fit A on B / pid5 | 1.330 | 1.044 to 1.451 | [0.889, 1.637] | unclear (hurts 3, unclear 2) |
| fit B on A / pid5 | 0.757 | 0.700 to 0.826 | [0.567, 0.885] | helps (helps 5) |
| own fit B on B / pid5 | 0.882 | 0.786 to 0.969 | [0.744, 1.023] | |
| own fit A on A / pid5 | 0.641 | 0.612 to 0.798 | [0.516, 0.850] | |
| fit A on B / own fit B | 1.497 | 1.229 to 1.693 | [1.028, 2.060] | |
| fit B on A / own fit A | 1.092 | 1.035 to 1.291 | [0.948, 1.501] | |
| share of own gain kept, A on B | -1.82 | -14.75 to -0.29 | | |
| share of own gain kept, B on A | 0.81 | 0.50 to 0.86 | | |

Per split, fit A on B / pid5: 1.451, 1.044, 1.413, 1.187, 1.330. Fit B on A / pid5: 0.826, 0.757, 0.815, 0.739,
0.700. The share of own gain kept on B swings widely because B's own gain over pid5 is small on some splits.

Combined interval, method: on each split the 20 held-out episodes are resampled with replacement 5,000 times
(seed 0 on split 0, [0, i] on split i) and the pooled RMS ratio is recomputed on each draw. The 25,000 draws of the
5 splits are pooled and the interval is their 2.5 and 97.5 percentiles. It is the interval of a mixture: it widens
both when one split's episodes are noisy and when the splits disagree.

Reading: the fit from B carries to A on every split. The fit from A is worse than pid5 on B on every split's point
value (1.04 to 1.45), but with split and episode noise together the interval reaches below 1, so the kit now calls
it "unclear" rather than "hurts". Direction unchanged; strength smaller than one split suggested.

## Privacy check

- `result.json` and `summary.md` of both runs (no `--share-names`): 0 hits for the owner name, the dataset names, the
  user name or `/home/`. The kit's own pre-write check also passed. The `work/` folders do name the datasets, as
  documented (they stay local).
- Gap found and fixed (commit 1fa2e79): with a local folder named `owner__name` (the layout of this cache and of the
  kit's own cache) or `datasets--owner--name` (the Hugging Face hub cache), the check knew only the whole folder
  name, so the owner name alone (for example in a `--task` note) would have passed. It now also blocks the pieces.
  New test `test_private_owner_inside_cache_folder_name`. The numbers are unchanged; nothing else in the kit needed
  a change: `so_follower`, the v3.0 layout and the cache folder layout all worked on real data.

- Five-split runs: `result.json` and `summary.md` of the Hub, local and `--split-seed-from-name` runs: 0 hits for
  the owner name, the dataset names, the user name or `/home/`. The content key that seeds the splits stays in
  `work/` and is not written to `result.json`.

## Limits

One arm, one pair, and B is probably policy output, not teleoperation (inference from the name, not checked here).
This check shows the kit computes the unit's numbers; it adds no new evidence about arms.
