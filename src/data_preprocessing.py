"""Compatibility entry point for the original repository layout."""

import sys

from peak_load_forecasting.cli import main


if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
