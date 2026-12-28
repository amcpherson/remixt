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
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0.005, 0.001), 0.14)
    for name, depth_min, depth_max in (('allele', 0.14, 0.15), ('total', 0.285, 0.295)):
        depth = densities[name]['depth']
        assert depth[0] < depth_min < depth_max < depth[-1]
        # The copy number states cover a good part of the plot
        assert (depth_max - depth_min) / (depth[-1] - depth[0]) > 0.4


def test_densities_cover_rare_zero_copy_segments():
    # Homozygous deletions of 0.1% of the genome, with normal depth too high for a range from zero
    read_depth = create_read_depth(0.1, 0.05, 0.001)
    read_depth.loc[:2, ['minor', 'major', 'total']] = [0.1, 0.1, 0.2]
    densities = remixt.visualize.read_depth_densities(read_depth, 0.1)
    for name, column, zero_copy_depth in (('allele', 'minor', 0.1), ('total', 'total', 0.2)):
        depth = np.array(densities[name]['depth'])
        assert 0. < depth[0] < zero_copy_depth
        near = np.abs(depth - zero_copy_depth) < 0.005
        assert np.max(np.array(densities[name][column])[near]) > 0.


def test_only_allele_densities_are_filtered():
    # Homozygous deletions, without allele depths for some as they have no genotyped reads
    read_depth = create_read_depth(0.1, 0.05, 0.001)
    read_depth.loc[:99, ['minor', 'major', 'total']] = [0.05, 0.05, 0.2]
    read_depth.loc[:49, ['minor', 'major']] = np.nan
    read_depth.loc[:99, 'high_quality'] = False
    densities = remixt.visualize.read_depth_densities(read_depth, 0.1)

    def fraction_near(name, column, value):
        depth = np.array(densities[name]['depth'])
        near = np.abs(depth - value) < 0.01
        return np.sum(np.array(densities[name][column])[near]) * (depth[1] - depth[0])

    assert fraction_near('total', 'total', 0.2) == pytest.approx(100 / 3000, rel=0.1)
    assert densities['allele']['depth'][0] > 0.05


def test_high_purity_densities_start_at_zero():
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.005, 0.1, 0.003), 0.005)
    assert densities['allele']['depth'][0] == 0.
    assert densities['allele']['depth'][-1] > 0.2


@pytest.mark.parametrize('name,column', [('allele', 'minor'), ('allele', 'major'), ('total', 'total')])
def test_densities_integrate_to_one(name, column):
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0.005, 0.001), 0.14)[name]
    depth_step = densities['depth'][1] - densities['depth'][0]
    assert np.sum(densities[column]) * depth_step == pytest.approx(1., abs=0.05)


def test_densities_do_not_depend_on_range():
    # A lower normal depth extends the range shown, but should not change the curves
    read_depth = create_read_depth(0.14, 0.005, 0.001)
    narrow = remixt.visualize.read_depth_densities(read_depth, 0.14)
    wide = remixt.visualize.read_depth_densities(read_depth, 0.1)
    for name, column in (('allele', 'minor'), ('allele', 'major'), ('total', 'total')):
        assert wide[name]['depth'][0] < narrow[name]['depth'][0]
        assert max(wide[name][column]) == pytest.approx(max(narrow[name][column]), rel=0.02)


def test_densities_of_equal_depths():
    densities = remixt.visualize.read_depth_densities(create_read_depth(0.14, 0., 0.), 0.14)
    depth = densities['allele']['depth']
    assert np.all(np.isfinite(depth))
    assert depth[-1] > depth[0]


def test_densities_of_single_segment():
    read_depth = create_read_depth(0.14, 0.005, 0.001, num_segments=1)
    assert remixt.visualize.read_depth_densities(read_depth, 0.14) is None
