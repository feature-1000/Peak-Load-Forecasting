"""Compatibility entry point for paper figures and tables."""

import sys

from peak_load_forecasting.cli import main


if __name__ == "__main__":
    main(["plot", *sys.argv[1:]])
