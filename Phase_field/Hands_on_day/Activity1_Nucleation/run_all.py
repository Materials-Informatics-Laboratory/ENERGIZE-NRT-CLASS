import argparse
from workflow import generate,train,diagram,validate,theory
p=argparse.ArgumentParser(); p.add_argument('--reference',action='store_true'); a=p.parse_args(); generate(a.reference); train(); diagram(); validate(); theory()
