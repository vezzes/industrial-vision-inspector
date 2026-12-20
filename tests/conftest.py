import pytest

from ivi.features import ResNetFeatures
from ivi.pipeline import TrainConfig, train_model


@pytest.fixture(scope="session")
def tiny_model():
    """A small model with a random-initialised backbone: needs no weights file and no network."""
    cfg = TrainConfig(n_train_items=16, n_cal_items=24, view_subsample=3, coreset_ratio=0.1, max_bank=800)
    return train_model(None, cfg, extractor=ResNetFeatures(None))
