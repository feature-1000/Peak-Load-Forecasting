# Data directory

The real load and meteorological records used in the paper are confidential and
are **not** included in this repository.

Create structurally compatible demonstration data with:

```bash
python data/generate_synthetic_data.py
```

This creates two ignored local files:

- `data/dataset.csv`
- `data/气象资料（国家站）.xlsx`

They reproduce the input schema only and do not contain, approximate, or derive
from the confidential observations. You may also point the command-line program
to private files stored outside the repository with `--load-path` and
`--weather-path`.
