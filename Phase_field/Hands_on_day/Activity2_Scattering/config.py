# Student settings. Keep the numerical grid fixed within a dataset.
GRID_SIZE = 128
DOMAIN_SIZE = 128.0
MEAN_COMPOSITIONS = [0.35, 0.50, 0.65]
KAPPA_VALUES = [0.5, 1.0, 2.0]
RANDOM_SEEDS = [42, 43]
W = 1.0
MOBILITY = 1.0
DT = 0.2
FINAL_TIME = 300.0
SNAPSHOTS = 16
SEED = 42
# Independent blind trajectories; select different compositions/kappa/seeds if desired.
UNKNOWN_CASES = [(0.40, 0.75, 101), (0.50, 1.4, 102), (0.60, 1.8, 103)]
UNKNOWN_TIMES = [80., 160., 300.]
# Show one trajectory in the experiment comparison; use an index from the generated data.
EXPERIMENT_TRAJECTORY = 0
