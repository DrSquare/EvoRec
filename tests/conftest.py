import pytest

from evorec.data import HeronConfig, from_heron, simulate, temporal_split


@pytest.fixture(scope="session")
def small_log():
    return simulate(HeronConfig(n_users=250, n_items=300, seed=3))


@pytest.fixture(scope="session")
def small_data(small_log):
    return from_heron(small_log, break_at=[35 * 24])


@pytest.fixture(scope="session")
def small_split(small_data):
    return temporal_split(small_data, 35 * 24)
