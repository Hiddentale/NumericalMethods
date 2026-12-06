import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags, linalg
import math


def solve_transport(
    initial_condition,
    boundary_condition,
    time_values,
    x_values,
    matrix_width,
    cfl_number,
) -> NDArray:
    """Approximates the transport equation through the use of the Lax-Wendroff scheme."""

    if not 0 < cfl_number < 1:
        raise ValueError("Cfl number has to be between 0 and 1")

    approximated_values = np.zeros((len(time_values), len(x_values)))
    approximated_values[0, :] = initial_condition(x_values)
    approximated_values[:, 0] = boundary_condition(time_values)

    tridiagonal = build_lax_wendroff_matrix(matrix_width, cfl_number)
    for n in range(len(time_values) - 1):
        approximated_values[n + 1, 1:-1] = tridiagonal @ approximated_values[n, 1:-1]
        approximated_values[n + 1, -1] = compute_outflow_boundary(
            approximated_values[n], cfl_number
        )
        approximated_values[n + 1, 1] += (
            1 / 2 * cfl_number * (1 + cfl_number)
        ) * approximated_values[n, 0]
        approximated_values[n + 1, -2] += (
            -1 / 2 * cfl_number * (1 - cfl_number)
        ) * approximated_values[n, -1]

    return approximated_values


def compute_outflow_boundary(approximated_values, cfl_number):
    return approximated_values[-1] - cfl_number * (
        approximated_values[-1] - approximated_values[-2]
    )


def compute_heat_source(u, time_values, alpha):
    u_t = np.gradient(u, time_values, axis=0, edge_order=2)
    return alpha * u_t**2


def build_lax_wendroff_matrix(matrix_width, cfl_number):
    """Constructs the tridagonal matrix S, for the approximation of the transport equation, given a matrix width."""
    diagonal = np.full(
        shape=matrix_width,
        fill_value=1 - np.pow(cfl_number, 2),
    )
    upper_diagonal = np.full(
        shape=matrix_width - 1, fill_value=-1 / 2 * cfl_number * (1 - cfl_number)
    )
    lower_diagonal = np.full(
        shape=matrix_width - 1, fill_value=1 / 2 * cfl_number * (1 + cfl_number)
    )
    S = diags([diagonal, upper_diagonal, lower_diagonal], [0, 1, -1], format="csc")
    return S


def compute_maximum_error(x_values, approximated_values, exact_solution, final_time):
    """Calculates the maximum error between components of two matrices."""
    difference = abs(exact_solution(x_values, final_time) - approximated_values[-1])
    return np.max(difference)


def compute_observed_orders(space_step_vector, error):
    """Estimates the local order of convergence, using p = log(error1/error2) / log(h1/h2)."""

    order_of_convergence = np.log(error[:-1] / error[1:]) / np.log(
        space_step_vector[:-1] / space_step_vector[1:]
    )
    return order_of_convergence


def solve_heat(
    initial_condition,
    boundary_condition_left,
    boundary_condition_right,
    time_values,
    x_values,
    matrix_width,
    mesh_fourier_number,
    time_delta,
    source=None,
) -> NDArray:
    """Approximates the heat equation through the use of the Crank-Nicolson scheme."""
    approximated_values = np.zeros((len(time_values), len(x_values)))
    approximated_values[0, :] = initial_condition(x_values)
    approximated_values[:, 0] = boundary_condition_left(time_values)
    approximated_values[:, -1] = boundary_condition_right(time_values)

    S = build_rhs_heat_matrix(matrix_width, mesh_fourier_number)
    M = build_lhs_heat_matrix(matrix_width, mesh_fourier_number)
    for n in range(len(time_values) - 1):
        b = S @ approximated_values[n, 1:-1]
        b[0] += (0.5 * mesh_fourier_number) * (
            approximated_values[n + 1, 0] + approximated_values[n, 0]
        )
        b[-1] += (0.5 * mesh_fourier_number) * (
            approximated_values[n + 1, -1] + approximated_values[n, -1]
        )
        if source is not None:
            b += 0.5 * time_delta * (source[n, 1:-1] + source[n + 1, 1:-1])
        approximated_values[n + 1, 1:-1] = linalg.spsolve(M, b)
    return approximated_values


def build_rhs_heat_matrix(matrix_width, mesh_fourier_number):
    """Constructs the tridiagonal matrix S, for the approximation of the heat equation, given a matrix width."""
    diagonal = np.full(
        shape=matrix_width,
        fill_value=1 - mesh_fourier_number,
    )
    lower_diagonal = np.full(
        shape=matrix_width - 1, fill_value=0.5 * mesh_fourier_number
    )
    S = diags([diagonal, lower_diagonal, lower_diagonal], [0, -1, 1], format="csc")
    return S


def build_lhs_heat_matrix(matrix_width, mesh_fourier_number):
    """Constructs the tridiagonal matrix M, for the approximation of the heat equation, given a matrix width."""
    diagonal = np.full(shape=matrix_width, fill_value=1 + mesh_fourier_number)
    lower_diagonal = np.full(
        shape=matrix_width - 1, fill_value=-0.5 * mesh_fourier_number
    )
    M = diags([diagonal, lower_diagonal, lower_diagonal], [0, -1, 1], format="csc")
    return M


def run_convergence_study(
    u_exact,
    u_0,
    g0_u,
    theta_exact,
    theta_0,
    g0_theta,
    g1_theta,
    c,
    kappa,
    alpha,
    cfl_number,
    final_time,
    manufactured_source,
    initial_number_of_spatial_points=(25, 50, 100, 200, 400),
):
    """Calculates the convergence order of the coupled system on an increasing set of spatial points."""
    if c <= 0 or kappa <= 0 or alpha <= 0:
        raise ValueError("c, kappa and alpha can't be less than or equal to zero.")

    u_errors = []
    theta_errors = []
    space_steps = []
    for number_of_spatial_points in initial_number_of_spatial_points:
        h = 1 / number_of_spatial_points
        number_of_time_steps = math.ceil(final_time * c / (cfl_number * h))
        dt = final_time / number_of_time_steps
        actual_cfl_number = c * dt / h
        actual_mesh_fourier_number = kappa * dt / (h**2)
        space_steps.append(h)
        x_values = np.linspace(start=0, stop=1, num=number_of_spatial_points + 1)
        time_values = np.linspace(
            start=0, stop=final_time, num=number_of_time_steps + 1
        )

        matrix_width = number_of_spatial_points - 1

        u = solve_transport(
            u_0,
            g0_u,
            time_values,
            x_values,
            matrix_width,
            actual_cfl_number,
        )
        u_errors.append(compute_maximum_error(x_values, u, u_exact, final_time))

        X, T = np.meshgrid(x_values, time_values)
        source_values = compute_heat_source(
            u, time_values, alpha
        ) + manufactured_source(X, T)

        theta = solve_heat(
            theta_0,
            g0_theta,
            g1_theta,
            time_values,
            x_values,
            matrix_width,
            actual_mesh_fourier_number,
            dt,
            source_values,
        )
        theta_errors.append(
            compute_maximum_error(x_values, theta, theta_exact, final_time)
        )
    space_steps = np.asarray(space_steps)
    u_errors = np.asarray(u_errors)
    theta_errors = np.asarray(theta_errors)
    return (
        space_steps,
        (u_errors, theta_errors),
        compute_observed_orders(space_steps, u_errors),
        compute_observed_orders(space_steps, theta_errors),
    )


if __name__ == "__main__":
    c, alpha, kappa, cfl_number, final_time = 1.0, 1.0, 1.0, 0.7, 1.0

    initial_number_of_spatial_points = (25, 50, 100, 200, 400)

    u_exact = lambda x, t: np.sin(2 * np.pi * (x - c * t))
    u_t = lambda x, t: -2 * c * np.pi * np.cos(2 * np.pi * (x - c * t))
    u_0 = lambda x: u_exact(x, 0)
    g0_u = lambda t: u_exact(0, t)

    theta_exact = lambda x, t: np.exp(-t) * np.cos(np.pi * x)
    theta_t = lambda x, t: -np.exp(-t) * np.cos(np.pi * x)
    theta_xx = lambda x, t: -np.pi**2 * np.exp(-t) * np.cos(np.pi * x)
    theta_0 = lambda x: theta_exact(x, 0)
    g0_theta = lambda t: theta_exact(0, t)
    g1_theta = lambda t: theta_exact(1, t)

    def manufactured_source(x, t):
        return theta_t(x, t) - kappa * theta_xx(x, t) - alpha * u_t(x, t) ** 2

    space_steps, (u_errors, theta_errors), orders_u, orders_theta = (
        run_convergence_study(
            u_exact,
            u_0,
            g0_u,
            theta_exact,
            theta_0,
            g0_theta,
            g1_theta,
            c,
            kappa,
            alpha,
            cfl_number,
            final_time,
            manufactured_source,
            initial_number_of_spatial_points,
        )
    )
    counts = np.rint(1 / space_steps).astype(int)
    print(
        f"\nConvergence study with c = {c}, kappa = {kappa}, alpha = {alpha}, cfl = {cfl_number}, T = {final_time}\n"
    )
    print(
        f"{'N':>6} {'h':>10} {'error u':>11} {'order u':>9} {'error theta':>13} {'order theta':>13}"
    )
    print(
        f"{counts[0]:>6} {space_steps[0]:>10.2e} {u_errors[0]:>11.2e} {'-':>9} {theta_errors[0]:>13.2e} {'-':>13}"
    )
    for n, h, error_u, order_u, error_theta, order_theta in zip(
        counts[1:],
        space_steps[1:],
        u_errors[1:],
        orders_u,
        theta_errors[1:],
        orders_theta,
    ):
        print(
            f"{n:>6} {h:>10.2e} {error_u:>11.2e} {order_u:>9.2f} {error_theta:>13.2e} {order_theta:>13.2f}"
        )
    print("\n")
