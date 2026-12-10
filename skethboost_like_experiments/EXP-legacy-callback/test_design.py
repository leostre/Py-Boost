"""Check the published schedules, paired blocks and resolved model parameters on CPU."""

from itertools import product

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from run import HERE, make_schedule


@pytest.mark.parametrize(("protocol", "expected_fits", "rounds"), [
    ("full", 150, 20000), ("smoke", 6, 25),
])
def test_complete_randomized_blocks(protocol, expected_fits, rounds):
    with initialize_config_dir(version_base="1.3", config_dir=str(HERE / "config")):
        cfg = compose(config_name="experiment", overrides=[f"protocol={protocol}"])
    schedule = make_schedule(cfg)
    assert len(schedule) == len(set(schedule)) == expected_fits
    arms = ["current", *cfg.scheduler_modes]
    expected = set(product(cfg.datasets, cfg.protocol.folds, arms, cfg.protocol.thresholds))
    assert set(schedule) == expected
    assert schedule == make_schedule(cfg)
    block_size = len(arms) * len(cfg.protocol.thresholds)
    for start in range(0, len(schedule), block_size):
        block = schedule[start:start + block_size]
        assert len({(ds, fold) for ds, fold, _, _ in block}) == 1
    assert cfg.model.ntrees == rounds and cfg.model.seed == cfg.seed
    assert cfg.model.history_subsample == 0.2
    assert OmegaConf.select(cfg, "output") == f"artifacts/{protocol}"


@pytest.mark.parametrize("mode", ["unsigned", "signed"])
def test_mode_switch(mode):
    with initialize_config_dir(version_base="1.3", config_dir=str(HERE / "config")):
        cfg = compose(config_name="experiment", overrides=[f"scheduler_modes={mode}"])
    assert {arm for _, _, arm, _ in make_schedule(cfg)} == {"current", mode}
