import numpy as np
import pandas as pd
import pytest

import remixt.analysis.readdepth
import remixt.utils


def create_read_depth(num_segments, num_artefacts, seed=0):
    """ Low purity sample, normal depth 0.14 and tumour depth 0.01, with low
    quality segments that have a spuriously low minor depth.
    """
    rng = np.random.RandomState(seed)
    num_loh = num_segments // 5
    minor = np.concatenate([
        rng.normal(0.14, 0.001, num_loh),
        rng.normal(0.15, 0.001, num_segments - num_loh),
        rng.normal(0.10, 0.005, num_artefacts),
    ])
    return pd.DataFrame({
        'minor': minor,
        'length': 500000,
        'high_quality': np.arange(len(minor)) < num_segments,
    })


@pytest.mark.parametrize('seed', range(5))
def test_minor_modes_ignore_low_quality_segments(seed):
    read_depth = create_read_depth(2000, 60, seed=seed)
    np.random.seed(seed)
    minor_modes = remixt.analysis.readdepth.calculate_minor_modes(read_depth)
    assert minor_modes.min() == pytest.approx(0.14, abs=0.003)


def test_minor_modes_few_high_quality_segments():
    # Percentile thresholds leave no high quality segments if all are equal
    read_depth = create_read_depth(2000, 0)
    read_depth['high_quality'] = False
    np.random.seed(0)
    minor_modes = remixt.analysis.readdepth.calculate_minor_modes(read_depth)
    assert minor_modes.min() == pytest.approx(0.14, abs=0.003)


def test_minor_modes_stable_between_seeds():
    # Overlapping modes, for which single k-means initializations differ
    rng = np.random.RandomState(0)
    minor = np.concatenate([
        rng.normal(0.142, 0.002, 1000),
        rng.normal(0.145, 0.002, 3000),
        rng.normal(0.150, 0.003, 500),
    ])
    read_depth = pd.DataFrame({'minor': minor, 'length': 500000, 'high_quality': True})

    lowest_modes = []
    for seed in range(10):
        np.random.seed(seed)
        lowest_modes.append(remixt.analysis.readdepth.calculate_minor_modes(read_depth).min())

    assert np.ptp(lowest_modes) < 0.0003


def test_weighted_resample_fixed_seed():
    data = np.arange(100.)
    weights = np.ones(100)

    np.random.seed(0)
    expected_next = np.random.random()

    np.random.seed(0)
    samples_1 = remixt.utils.weighted_resample(data, weights)
    # The global random state is not affected
    assert np.random.random() == expected_next

    np.random.seed(1)
    samples_2 = remixt.utils.weighted_resample(data, weights)
    assert np.array_equal(samples_1, samples_2)
