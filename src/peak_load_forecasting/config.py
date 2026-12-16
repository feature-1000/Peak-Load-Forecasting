from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PipelineConfig:
    """All paths and reproducibility settings used by the pipeline."""

    project_root: Path = PROJECT_ROOT
    load_path: Path = PROJECT_ROOT / "data" / "dataset.csv"
    weather_path: Path = PROJECT_ROOT / "data" / "气象资料（国家站）.xlsx"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    figures_dir: Path = PROJECT_ROOT / "Figure"
    tables_dir: Path = PROJECT_ROOT / "Tables"
    issue_hour_local: int = 23
    target_hours: tuple[int, ...] = tuple(range(10, 23))
    test_ratio: float = 0.20
    random_state: int = 42
    n_estimators: int = 100
    max_features: int = 500
    load_lag_start: int = 1
    load_lag_count: int = 7
    tabpfn_device: str = "cpu"

    def resolve(self) -> "PipelineConfig":
        root = Path(self.project_root).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        self.project_root = root.resolve()
        for field in (
            "load_path",
            "weather_path",
            "artifacts_dir",
            "figures_dir",
            "tables_dir",
        ):
            value = Path(getattr(self, field)).expanduser()
            if not value.is_absolute():
                value = self.project_root / value
            setattr(self, field, value.resolve())
        return self

    def ensure_output_dirs(self) -> None:
        for path in (self.artifacts_dir, self.figures_dir, self.tables_dir):
            path.mkdir(parents=True, exist_ok=True)

    def as_serializable_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in values.items()
        }
