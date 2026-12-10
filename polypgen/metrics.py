"""Source-validation threshold selection."""

import numpy as np


THRESHOLD_PERCENT = (35, 40, 45, 50, 55, 60, 65)
BOOTSTRAP_DRAWS = 1000

def choose_validation_threshold(group_dice, source_centres, seed):
    priority = np.array(sorted(
        range(len(THRESHOLD_PERCENT)),
        key=lambda index: (
            abs(THRESHOLD_PERCENT[index] - 50),
            -THRESHOLD_PERCENT[index],
        ),
    ))
    mean_dice = group_dice.mean(axis=0)
    winner = int(priority[np.argmax(mean_dice[priority])])

    rng = np.random.Generator(np.random.PCG64(seed))
    centres = np.asarray(source_centres)
    bootstrap_scores = np.zeros((BOOTSTRAP_DRAWS, len(THRESHOLD_PERCENT)))

    for centre in sorted(set(source_centres)):
        stratum = group_dice[centres == centre]
        draws = rng.integers(len(stratum), size=(BOOTSTRAP_DRAWS, len(stratum)))
        bootstrap_scores += stratum[draws].sum(axis=1)

    bootstrap_winners = priority[np.argmax(bootstrap_scores[:, priority], axis=1)]
    stable_draws = int(np.count_nonzero(np.abs(bootstrap_winners - winner) <= 1))

    fixed = THRESHOLD_PERCENT.index(50)
    applied = winner if stable_draws >= 800 else fixed
    return mean_dice, winner, applied, stable_draws
