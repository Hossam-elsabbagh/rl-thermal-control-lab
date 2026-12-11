import numpy as np
import pytest

from controllers.mpc_v3 import AdaptiveMPC
from environment.scenarios import default_plant
from environment.scenarios_v2 import read_split_v2
from environment.tariff import load_tariff
from environment.tariff_v3 import TariffEnvV3
from scripts.tariff_mechanism_v3 import schedules


def test_adaptive_mpc_starts_from_nominal_model_and_applies_supported_estimates():
    case = read_split_v2("validation_v2")[0]
    obs, _ = TariffEnvV3(identify=True).reset(options={"scenario": case})
    policy = AdaptiveMPC(load_tariff())
    first = policy(obs)
    assert -1. <= first <= 1.
    assert policy.controller.plant == default_plant()
    obs[-3:] = [.5, .2, 1.]
    assert np.isfinite(policy(obs))
    assert policy.controller.plant.capacity == pytest.approx(default_plant().capacity / 1.5)
    policy.reset()
    assert policy.controller.plant == default_plant()


def test_tariff_counterfactual_changes_price_spread_without_moving_mean_or_scale():
    variants = schedules()
    means = [np.mean(tariff.hourly_prices) for tariff in variants.values()]
    assert means == pytest.approx([means[0]] * 3)
    assert len({tariff.price_scale for tariff in variants.values()}) == 1
    assert np.std(variants["flat"].hourly_prices) == pytest.approx(0.)
    assert np.std(variants["steeper"].hourly_prices) > np.std(variants["real"].hourly_prices)