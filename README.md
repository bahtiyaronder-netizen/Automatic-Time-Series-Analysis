# Automatic Time Series Model Selection

Modular Python implementation of the existing ARIMA, ARCH and GARCH time-series workflow.

## Project structure

```text
Automatic-Time-Series-Model-Selection/
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── notebooks/
│   └── .gitkeep
├── src/
│   └── atsms/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── diagnostics.py
│       ├── arima.py
│       ├── volatility.py
│       ├── forecasting.py
│       ├── visualization.py
│       ├── reporting.py
│       ├── pipeline.py
│       └── cli.py
├── tests/
│   └── test_data.py
├── pyproject.toml
└── requirements.txt
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install the project and dependencies:
```bash
pip install -e .
```

## Run with the built-in example data

From the project root:
```bash
python -m atsms.cli
```

Or:
```bash
atsms
```

## Use with your own data

```python
from atsms import AnalysisConfig, run_analysis

values = [35, 38, 45, 50, 53, 54]
config = AnalysisConfig(forecast_steps=1)

result = run_analysis(values, config=config, make_plot=True, print_report=True)

print(result.best_arima_name)
print(result.forecasts)
```

For a CSV file with a numeric column:
```python
import pandas as pd
from atsms import AnalysisConfig, run_analysis

df = pd.read_csv("data/my_series.csv")
result = run_analysis(df["value"], config=AnalysisConfig(), make_plot=True)
```

## Important note about this refactor

This first development stage is an architectural refactor. The existing statistical workflow and its model-selection rules are intentionally retained:
- ARIMA orders are searched over the configured p, d and q ranges.
- ARIMA candidates are ranked by AIC.
- ADF, ARCH-LM and Ljung-Box diagnostics retain their existing conditions.
- ARCH/GARCH estimation is attempted only when the existing ARCH-LM and minimum-observation conditions are met.
- ARCH/GARCH candidates are ranked by AIC.
- Forecasts and confidence intervals are obtained from the selected ARIMA model.

No new statistical method or model-selection criterion is introduced in this stage. The default example still contains only six observations, so the ARCH/GARCH minimum-observation requirement will not be met. Use a sufficiently long series when evaluating conditional volatility models.

## Design direction

The modules separate configuration, input validation, statistical estimation, diagnostics, forecasting, visualization and reporting. This allows later additions such as a web interface, alternative model classes, data repositories and export services without placing all logic in one notebook.

## License

No license has been selected yet. Until a license is added, the repository should not be treated as granting general permission to reuse, modify or distribute the code.
