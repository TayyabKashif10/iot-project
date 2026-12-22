"""Figures, tables and numbers.tex from the data of one tier."""

import argparse

from v2v.viz.figures import analyse

ap = argparse.ArgumentParser()
ap.add_argument("--tier", default="smoke", choices=("smoke", "quick", "full"))
analyse(ap.parse_args().tier)
