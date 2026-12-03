import numpy as np
import pytest
from num_pde_project import evaluate_empirical_convergence_heat


@pytest.mark.parametrize("kappa, mesh_fourier", [(1.0, 0.8), (2.0, 0.5)])
def test_heat_second_order(kappa, mesh_fourier):
    theta_exact = lambda x, t: np.exp(-kappa * np.pi**2 * t) * np.cos(np.pi * x)
    _, _, orders = evaluate_empirical_convergence_heat(
        lambda x: theta_exact(x, 0),
        lambda t: theta_exact(0, t),
        lambda t: theta_exact(1, t),
        mesh_fourier,
        theta_exact,
        kappa,
        final_time=1.0,
    )
    assert orders[-1] > 1.9
