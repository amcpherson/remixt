import numpy as np
import pandas as pd
import pytest

import remixt.visualize


def create_read_depth(h_normal, h_tumour, noise, num_segments=3000):
    """ Segments with 0 or 1 minor and 1 or 2 major copies.
    """
    rng = np.random.RandomState(0)
    minor_cn = rng.randint(0, 2, num_segments)
    major_cn = rng.randint(1, 3, num_segments)
    minor = h_normal + h_tumour * minor_cn + rng.normal(0, noise, num_segments)
    major = h_normal + h_tumour * major_cn + rng.normal(0, noise, num_segments)
    return pd.DataFrame({
        'minor': np.maximum(minor, 0.),
        'major': np.maximum(major, 0.),
        'total': np.maximum(minor + major, 0.),
        'length': 500000,
        'high_quality': True,
    })


def test_low_purity_densities_cover_data():
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0.005, 0.001))
    for name, depth_min, depth_max in (('allele', 0.14, 0.15), ('total', 0.285, 0.295)):
        depth = densities[name]['depth']
        assert depth[0] < depth_min < depth_max < depth[-1]
        # The copy number states cover a good part of the plot
        assert (depth_max - depth_min) / (depth[-1] - depth[0]) > 0.4


def test_high_purity_densities_start_at_zero():
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.005, 0.1, 0.003))
    assert densities['allele']['depth'][0] == 0.
    assert densities['allele']['depth'][-1] > 0.2


@pytest.mark.parametrize('name,column', [('allele', 'minor'), ('allele', 'major'), ('total', 'total')])
def test_densities_integrate_to_one(name, column):
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0.005, 0.001))[name]
    depth_step = densities['depth'][1] - densities['depth'][0]
    assert np.sum(densities[column]) * depth_step == pytest.approx(1., abs=0.05)


def test_densities_of_equal_depths():
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0., 0.))
    depth = densities['allele']['depth']
    assert np.all(np.isfinite(depth))
    assert depth[-1] > depth[0]


def test_densities_of_single_segment():
    read_depth = create_read_depth(0.14, 0.005, 0.001, num_segments=1)
    assert remixt.visualize.read_depth_densities(read_depth) is None
