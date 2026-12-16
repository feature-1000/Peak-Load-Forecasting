"""Compatibility entry point for optional TabPFN SHAP analysis."""

import sys

from peak_load_forecasting.cli import main


if __name__ == "__main__":
    main(["shap", *sys.argv[1:]])
