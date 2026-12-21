# In-Depth Usage

## Using Generators Directly

Fit a generator on real data, then call `generate()` to create synthetic rows.
Here, `category` and `target` are categorical columns; all other columns are numerical.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from synthyverse.generators import ARFGenerator

X = pd.read_csv("data.csv")
discrete_features = ["category", "target"]
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

generator = ARFGenerator(random_state=42)
generator.fit(X_train, discrete_features=discrete_features)
X_syn = generator.generate(len(X_train))
```

Use `DataProcessor` when you need shared preprocessing, such as imputation or
constraints. See the [generator API](api/generators.rst) for available models and options.

## Using Metrics Directly

Call a metric's `evaluate()` method to compare synthetic and real data.
For example, `Marginals` compares individual column distributions.
The examples below reuse the datasets above.

```python
from synthyverse.evaluation import Marginals

results = Marginals().evaluate(
    X=X_train,
    X_syn=X_syn,
    discrete_features=discrete_features,
)
```

Some metrics also require held-out real data via `X_test`.
See the [evaluation API](api/evaluation.rst) for fidelity, utility, and privacy metrics.

## Using SynthyverseGenerator

`SynthyverseGenerator` wraps a generator with `DataProcessor` to handle
preprocessing and restore the original data format after generation.

```python
from synthyverse.generators import SynthyverseGenerator

generator = SynthyverseGenerator(
    "arf", missing_imputation_method="median", random_state=42
)
generator.fit(X_train, discrete_features=discrete_features)
X_syn = generator.generate(len(X_train))
```

## Using TabularMetricEvaluator

`TabularMetricEvaluator` runs several metrics in one call and returns their scores
in a dictionary.

```python
from synthyverse.evaluation.eval import TabularMetricEvaluator

evaluator = TabularMetricEvaluator(metrics=["marginals", "dcr"])
results = evaluator.evaluate(
    X=X_train,
    X_syn=X_syn,
    X_test=X_test,
    discrete_features=discrete_features,
)
```

## Using TabularSynthesisBenchmark

`TabularSynthesisBenchmark` handles data splitting, preprocessing, training,
generation, and evaluation across repeated runs. Results are returned as a pandas
DataFrame and saved to CSV.

```python
from synthyverse.benchmark.synthesis import TabularSynthesisBenchmark

benchmark = TabularSynthesisBenchmark(
    X=X,
    generator="arf",
    generator_params={},
    categorical_features=discrete_features,
    target_column="target",
    random_state=42,
)
results = benchmark.run(
    metrics=["marginals", "dcr"],
    n_train_seeds=3,
    n_sets=2,
)
```

This trains on three data splits and evaluates two synthetic datasets per split.
See the [benchmark API](api/benchmarking.rst) for saving models and other options.
