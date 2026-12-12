"""Rebuild client features from the walkthrough with scikit-link."""

from pathlib import Path

import pandas as pd
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer

data = Path(__file__).parent / "data"
clients = pd.read_csv(data / "clients.csv", usecols=["client_id"])
loans = pd.read_csv(data / "loans.csv", usecols=["client_id", "loan_id", "loan_amount"])
payments = pd.read_csv(data / "payments.csv", usecols=["loan_id", "payment_amount"])

# Each payment belongs to one loan. Only loans and clients need their own key.
db = Database(
    tables={"clients": clients, "loans": loans, "payments": payments},
    primary_keys={"clients": "client_id", "loans": "loan_id", "payments": None},
    relationships=[
        ("loans.client_id", "clients.client_id"),
        ("payments.loan_id", "loans.loan_id"),
    ],
)
featurizer = RelationalFeaturizer(
    db,
    entity="clients",
    primitives=["count", "mean", "sum"],
    max_relationship_depth=2,
).set_output(transform="pandas")
features = featurizer.fit_transform(clients)

# Check each level separately. Joining payments before averaging loans would
# overweight loans with more payments.
by_client = payments.merge(loans, on="loan_id", validate="many_to_one")
for path, column, frame in [
    ("loans", "loan_amount", loans),
    ("loans.payments", "payment_amount", by_client),
]:
    values = frame.groupby("client_id")[column]
    for primitive in ("count", "mean", "sum"):
        argument = path if primitive == "count" else f"{path}.{column}"
        expected = clients.client_id.map(values.agg(primitive))
        pd.testing.assert_series_equal(
            features[f"{primitive}({argument})"], expected, check_dtype=False, check_names=False
        )

print(clients.join(features).head().to_string(index=False))
