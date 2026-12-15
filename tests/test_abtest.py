import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from analysis.abtest import balance, holm, mean_difference, minimum_detectable_lift, srm_check, two_proportions

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_srm_flags_a_lopsided_split_and_passes_an_even_one():
    assert srm_check([10_500, 9_500]) < 0.001
    assert srm_check([10_000, 10_010]) > 0.5


def test_two_proportions_diff_lift_and_ci():
    r = two_proportions(120, 10_000, 60, 10_000)
    assert r['diff'] == pytest.approx(0.006)
    assert r['lift'] == pytest.approx(1.0)
    assert r['ci_low'] < r['diff'] < r['ci_high']
    assert r['ci_low'] > 0 and r['p_value'] < 0.001


def test_two_proportions_no_effect_has_ci_across_zero():
    r = two_proportions(60, 10_000, 60, 10_000)
    assert r['diff'] == 0 and r['ci_low'] < 0 < r['ci_high'] and r['p_value'] > 0.9


def test_mean_difference_recovers_a_known_effect_and_is_reproducible():
    rng = np.random.default_rng(1)
    c = rng.exponential(10, 5_000)
    t = rng.exponential(10, 5_000) + 2
    r = mean_difference(t, c, n_boot=500)
    assert r['ci_low'] < 2 < r['ci_high']
    assert mean_difference(t, c, n_boot=500) == r  # fixed seed


def test_balance_is_near_zero_for_random_arms_and_catches_a_shift():
    rng = np.random.default_rng(2)
    d = pd.DataFrame({'arm': rng.choice(['A', 'B'], 20_000), 'x': rng.normal(size=20_000)})
    assert balance(d, 'arm', 'A', ['x']).smd.abs().max() < 0.05
    d.loc[d.arm == 'B', 'x'] += 0.5
    assert balance(d, 'arm', 'A', ['x']).smd.iloc[0] == pytest.approx(0.5, abs=0.05)


def test_holm_adjusts_in_order():
    assert list(holm([0.01, 0.04])) == pytest.approx([0.02, 0.04])


def test_minimum_detectable_lift_shrinks_with_sample_size():
    small, large = minimum_detectable_lift(0.006, 5_000), minimum_detectable_lift(0.006, 50_000)
    assert large < small
    assert 0.3 < minimum_detectable_lift(0.0057, 21_306) < 0.5


RESULTS = ROOT / 'outputs' / 'results.json'


@pytest.mark.skipif(not RESULTS.exists(), reason='run python -m analysis.run first (needs the raw data)')
def test_published_results_hold():
    r = json.loads(RESULTS.read_text())
    assert sum(r['arm_sizes'].values()) == 64_000
    assert r['srm_p_value'] > 0.05 and r['max_abs_smd'] < 0.1  # randomization held
    e = pd.read_csv(ROOT / 'outputs' / 'effects.csv').set_index(['arm', 'metric'])
    assert e.loc[('Mens E-Mail', 'conversion'), 'ci_low'] > 0
    assert e.loc[('Womens E-Mail', 'conversion'), 'ci_low'] > 0
