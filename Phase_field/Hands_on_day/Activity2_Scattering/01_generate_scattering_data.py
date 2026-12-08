import argparse
from workflow import generate
p=argparse.ArgumentParser(); p.add_argument('--reference',action='store_true'); generate(p.parse_args().reference)
