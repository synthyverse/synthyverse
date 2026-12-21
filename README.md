<img src="https://raw.githubusercontent.com/synthyverse/synthyverse/main/logo/logo.png" alt="Synthyverse logo" width="250">

# synthyverse

Generate and evaluate synthetic tabular data in Python.

## Installation

Install synthyverse with Python 3.12 or later:

```bash
pip install synthyverse
```

Optional extras:

- `pip install "synthyverse[ctgan]"` adds `CTGANGenerator` and `TVAEGenerator`.
- `pip install "synthyverse[tabpfn]"` adds `TabPFNGenerator`.

See [Licensing](docs/source/licensing.md) for dependency license details.

## First Synthetic Dataset

Import a generator (such as `ARFGenerator`) to immediately start training tabular generative models and generate synthetic data:

```python
import pandas as pd
from synthyverse.generators import ARFGenerator

X = pd.read_csv("data.csv")

generator = ARFGenerator(random_state=42)
generator.fit(X, discrete_features=["category", "target"])
X_syn = generator.generate(1000)
```

Replace `discrete_features` with your categorical/ordinal column names (including the target column if it is ordinal). All other columns should be numerical.

See the [documentation](https://synthyverse.readthedocs.io) for generators,
metrics, and benchmarking examples.
