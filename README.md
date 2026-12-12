# automated-feature-engineering
Automated feature engineering in Python with [Featuretools](https://github.com/alteryx/featuretools)

## Try the same data with scikit-link

The [original notebook](walk_through/Automated_Feature_Engineering.ipynb) walks through Featuretools.
For a shorter exercise on Python 3.12 or later, run [relational_features.py](walk_through/relational_features.py)
from the repository root in a fresh environment.

```sh
python -m pip install "scikit-link[pandas]==0.2.0"
python walk_through/relational_features.py
```

The script builds six features per client and checks all six against pandas.
Try explaining why joining payments to loans before averaging loan amounts
would give some loans more weight. Then compare the one-hop loan mean with
the two-hop payment total in the output.
