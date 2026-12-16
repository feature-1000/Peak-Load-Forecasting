"""Compatibility entry point for training all comparison models."""

import sys

from peak_load_forecasting.cli import main


if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
