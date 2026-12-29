# Installation

Use Python 3.10 or newer. Run this command in the environment where you will analyze your data.

```bash
python -m pip install tenure
```

Pip installs pandas, NumPy, SciPy, lifelines, and Matplotlib automatically.

## Verify your installation

Run the following in a Python session or notebook in the same environment.

```python
import tenure

print(tenure.__version__)
result = tenure.naive_vs_corrected_demo()
print(f"${result['ltv_dollar_diff']:.2f}")  # $10.35
```

The demo uses simulated data. Continue to the [quickstart](tutorials/quickstart.md)
to understand the difference, or [load your own data](tutorials/your-data.md).
