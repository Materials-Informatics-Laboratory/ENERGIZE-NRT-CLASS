# Student settings: edit this file, not the solver or ML code.
INITIAL_RADII = [2, 4, 6, 8, 10, 12]
DRIVING_FORCES = [0.03, 0.05, 0.075, 0.11]
KAPPA_VALUES = [0.75, 1.0, 1.5]
GRID_SIZE = 128
DOMAIN_SIZE = 64.0
FINAL_TIME = 15.0
W = 1.0
MOBILITY = 1.0
GROWTH_TOL = 0.003
SEED = 42
# None automatically chooses six unseen cases, including near-boundary cases.
# To choose your own, replace None with a list of [R0, drive, kappa] triples.
VALIDATION_CASES = None
THEORY_CASES = [(0.04, 1.0), (0.065, 1.0), (0.09, 1.0)]
