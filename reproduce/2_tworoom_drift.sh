#!/usr/bin/env bash
# Part 2: released LeWM on TwoRoom under drift (tag sweep1), then full fine-tunes on replayed data
# with and without drift (tag finetune, and phase2 for the seed-robustness re-evaluation).
# Needs the released tworoom checkpoint and dataset in $STABLEWM_HOME (see README). ~8 h on a GTX 1650.
set -u; source "$(dirname "$0")/common.sh"

# 2a. Drift sweep: every planner on the same 50 start/goal pairs, LeWM's own eval protocol.
for s in "none 0 all" "random_sign 1 all" "random_sign 2 all" "random_sign 4 all" "gaussian 2 all" \
         "random_sign_episode 2 all" "constant 2 all" "random_sign 2 door" "random_sign 4 door"; do
  read -r mode strength region <<< "$s"
  for pol in lewm oracle_mean oracle random; do
    ev --planner swm --policy $pol --drift-mode $mode --drift-strength $strength --drift-region $region --tag sweep1
  done
done
$PY scripts/lewm_figures.py --tag sweep1     # -> figures/lewm_drift.png

# 2b. Replay the recorded actions of the first 1500 episodes with and without drift.
$PY scripts/collect_drift_data.py --drift-mode none --drift-strength 0            # -> tworoom_none0
$PY scripts/collect_drift_data.py --drift-mode random_sign --drift-strength 4     # -> tworoom_random_sign4

# 2c. Full fine-tunes (encoder + predictor, LeWM loss), identical recipe, 2 seeds. ~40 min each.
for seed in 0 1; do
  sfx=$([ $seed = 0 ] && echo "" || echo "_s$seed")
  extra=$([ $seed = 0 ] && echo "" || echo "--seed $seed")   # seed 0 = the script's default seed
  for data in none0 random_sign4; do
    $PY scripts/lewm_finetune.py --data tworoom_$data --name ft_$data$sfx --steps 600 $extra
  done
done

# Original fine-tune evaluation (tag finetune, stable-worldmodel planner as in 2a).
for ck in ft_none0 ft_random_sign4; do
  for d in "none 0" "random_sign 4" "constant 2" "random_sign_episode 2"; do
    read -r mode strength <<< "$d"
    ev --planner swm --tag finetune --policy lewm --checkpoint $ck --drift-mode $mode --drift-strength $strength
  done
done

# 2d. Evaluation on LeWM's schedule (execute 25 steps, final-only cost), tag phase2.
for d in "none 0" "random_sign 4" "constant 2" "random_sign_episode 2"; do
  read -r mode strength <<< "$d"
  for seed in 42 43; do ev --tag phase2 --policy lewm --checkpoint tworoom --drift-mode $mode --drift-strength $strength --seed $seed; done
  ev --tag phase2 --policy oracle_mean --oracle-device cpu --drift-mode $mode --drift-strength $strength --seed 43
  for ck in ft_none0 ft_none0_s1 ft_random_sign4 ft_random_sign4_s1; do
    ev --tag phase2 --policy lewm --checkpoint $ck --drift-mode $mode --drift-strength $strength
  done
done
