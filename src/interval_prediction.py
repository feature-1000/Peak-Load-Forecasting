"""Compatibility entry point for TabPFN point and interval prediction."""

import sys

from peak_load_forecasting.cli import main


if __name__ == "__main__":
    main(["train", "--models", "TabPFN", *sys.argv[1:]])
