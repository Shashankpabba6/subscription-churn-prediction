import pytest

from churn import data
from churn.features import build_snapshots


@pytest.fixture(scope="session")
def small_data():
    return data.simulate(n_initial=800, monthly_signups=60, seed=11)


@pytest.fixture(scope="session")
def snapshots(small_data):
    return build_snapshots(*small_data)
