#!/usr/bin/env bash
# Part 3: a hidden per-episode drift sign (tag phase2). Data, predictor-only fine-tunes, probes,
# coverage, and all evaluations. ~14 h on a GTX 1650 (each LeWM eval with replanning every 5 steps
# takes ~15 min); the oracle-type planners run on the CPU and can go in parallel.
set -u; source "$(dirname "$0")/common.sh"
R5="--receding 5 --cost all"          # replan every block of 5 steps; distance summed over block ends
EPN="--drift-mode episode_noisy --drift-strength 2 --drift-noise 2"
RSE="--drift-mode random_sign_episode --drift-strength 2"
CON="--drift-mode constant --drift-strength 2"
RS4="--drift-mode random_sign --drift-strength 4"
NONE="--drift-mode none"

# 3a. Data: per-episode sign with per-step noise; frozen-encoder embeddings of it and of no-drift data.
$PY scripts/collect_drift_data.py --drift-mode episode_noisy --drift-strength 2 --drift-noise 2  # -> tworoom_episode_noisy2n2
$PY scripts/embed_cache.py --data tworoom_episode_noisy2n2
$PY scripts/embed_cache.py --data tworoom_none0

# 3b. Predictor-only fine-tunes, 3 variants x 3 seeds (~5 min each).
for s in 0 1 2; do
  $PY scripts/predictor_finetune.py --data tworoom_none0            --name pft_none_s$s    --seed $s
  $PY scripts/predictor_finetune.py --data tworoom_episode_noisy2n2 --name pft_epn_s$s     --seed $s
  $PY scripts/predictor_finetune.py --data tworoom_episode_noisy2n2 --name pft_epnsign_s$s --seed $s --context sign
done

# 3c. Linear probes for the sign, and the state-coverage comparison.
$PY scripts/probe_sign.py --data tworoom_episode_noisy2n2 --models tworoom pft_none_s0 pft_epn_s0 pft_epn_s1 pft_epn_s2
$PY scripts/coverage.py

# 3d. Planners with the true simulator (CPU).
export OMP_NUM_THREADS=3
for d in "$EPN" "$RSE" "$CON" "$NONE"; do
  for p in oracle oracle_mean filter filter_mean; do ev --tag phase2 --policy $p --oracle-device cpu $d $R5; done
done
ev --tag phase2 --policy random $EPN $R5
for seed in 42 43; do for p in oracle oracle_mean; do
  ev --tag phase2 --policy $p --oracle-device cpu $RS4 $R5 --seed $seed
  ev --tag phase2 --policy $p --oracle-device cpu $RS4 --receding 25 --cost all --seed $seed
done; done

# 3e. LeWM (GPU).
L="--tag phase2 --policy lewm"
for h in 1 3; do ev $L --checkpoint tworoom --history $h $NONE $R5; ev $L --checkpoint tworoom --history $h $EPN $R5; done
for s in 0 1 2; do
  ev $L --checkpoint pft_epn_s$s  --history 3 $EPN $R5
  ev $L --checkpoint pft_none_s$s --history 3 $EPN $R5
  ev $L --checkpoint pft_epnsign_s$s --history 3 --context sign $EPN $R5
done
ev $L --checkpoint pft_epn_s0 --history 1 $EPN $R5
for d in "$RSE" "$CON"; do                                   # transfer to noise-free drift
  ev $L --checkpoint tworoom --history 3 $d $R5
  for s in 0 1 2; do
    ev $L --checkpoint pft_none_s$s --history 3 $d $R5
    ev $L --checkpoint pft_epn_s$s  --history 3 $d $R5
  done
  ev $L --checkpoint pft_epnsign_s0 --history 3 --context sign $d $R5
done
for seed in 42 43; do                                        # replanning ablation
  ev $L --checkpoint tworoom $RS4 $R5 --seed $seed
  ev $L --checkpoint tworoom $RS4 --receding 25 --cost all --seed $seed
done

$PY scripts/phase2_tables.py                 # -> results/phase2_tables.md
