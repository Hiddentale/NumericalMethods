import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags, linalg
import polars as pl
import math


def plot_function(
    x: NDArray,
    approximate_list: list[NDArray],
    exact_list: list[NDArray],
    figurename: str,
):
    """Plots the adjusted function

    Arguments:
        x: NDArray containing values for the x axes
        approximate_list: NDArray containing the values for the approximate solution
        exact_list: NDArray containing the values for the exact solution
        figurename: name to save the figure as
    """
    _, ax = plt.subplots()
    for approximate, exact in zip(approximate_list, exact_list):
        (line,) = ax.plot(x, approximate)
        ax.plot(x, exact, "--", color=line.get_color())

    ax.plot([], [], "k-", label="Approximate")
    ax.plot([], [], "k--", label="Exact")

    ax.set_xlabel("x", fontsize=14, fontweight="bold")
    ax.set_ylabel("u", fontsize=14, fontweight="bold")
    ax.legend()

    plt.tight_layout()
    plt.savefig(figurename, dpi=150, bbox_inches="tight")


def visualize_matrix(approximated_values, x_values, time_values):
    df = pl.DataFrame(
        approximated_values,
        schema=[f"x={x:.2f}" for x in x_values],
        orient="row",
    ).insert_column(0, pl.Series("t", time_values))

    print(df)


def approximate_transport_equation(
    initial_condition,
    boundary_condition,
    time_values,
    x_values,
    number_of_interior_points,
    cfl_number,
) -> NDArray:
    """Approximates the transport equation through the use of the Lax-Wendroff scheme."""
    approximated_values = np.zeros((len(time_values), len(x_values)))
    approximated_values[0, :] = initial_condition(x_values)
    approximated_values[:, 0] = boundary_condition(time_values)

    tridiagonal = transport_equation_construct_S(number_of_interior_points, cfl_number)
    for n in range(len(time_values) - 1):
        approximated_values[n + 1, 1:-1] = tridiagonal @ approximated_values[n, 1:-1]
        approximated_values[n + 1, -1] = upwind_scheme(
            approximated_values[n], cfl_number
        )
        approximated_values[n + 1, 1] += (
            1 / 2 * cfl_number * (1 + cfl_number)
        ) * approximated_values[n, 0]
        approximated_values[n + 1, -2] += (
            -1 / 2 * cfl_number * (1 - cfl_number)
        ) * approximated_values[n, -1]

    return approximated_values


def upwind_scheme(approximated_values, cfl_number):
    return approximated_values[-1] - cfl_number * (
        approximated_values[-1] - approximated_values[-2]
    )


def compute_heat_source(u, time_values, alpha):
    u_t = np.gradient(u, time_values, axis=0, edge_order=2)
    return alpha * u_t**2


def transport_equation_construct_S(matrix_width, cfl_number):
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


def calculate_error(x_values, approximated_values, exact_solution, final_time):
    """Calculates the maximum error between components of two matrices."""
    difference = abs(exact_solution(x_values, final_time) - approximated_values[-1])
    return np.max(difference)


def convergence_order(space_step_vector, error):
    """Estimates the local order of convergence, using p = log(error1/error2) / log(h1/h2)."""

    order_of_convergence = np.log(error[:-1] / error[1:]) / np.log(
        space_step_vector[:-1] / space_step_vector[1:]
    )
    return order_of_convergence


def plot_error(space_step_vector, error):
    """Plots the given error on a loglog graph."""
    _, ax = plt.subplots()
    ax.loglog(space_step_vector, error)
    ax.set_xlabel("number of spatial points", fontsize=14, fontweight="bold")
    ax.set_ylabel("error", fontsize=14, fontweight="bold")
    plt.grid()
    plt.show()


def evaluate_empirical_convergence_transport(
    u_0,
    g0_u,
    cfl_number,
    u_exact,
    final_time,
    c,
    initial_number_of_spatial_points=[25, 50, 100, 200, 400],
):
    errors = []
    space_steps = []
    for number_of_spatial_points in initial_number_of_spatial_points:
        space_step = 1 / number_of_spatial_points
        number_of_time_steps = math.ceil(final_time * c / (cfl_number * space_step))
        time_step = final_time / number_of_time_steps
        actual_cfl_number = c * time_step / space_step
        space_steps.append(space_step)
        x_values = np.linspace(start=0, stop=1, num=number_of_spatial_points + 1)
        time_values = np.linspace(
            start=0, stop=final_time, num=number_of_time_steps + 1
        )

        number_of_interior_points = int((1 / space_step) - 1)

        approximated_values = approximate_transport_equation(
            u_0,
            g0_u,
            time_values,
            x_values,
            number_of_interior_points,
            actual_cfl_number,
        )
        errors.append(
            calculate_error(x_values, approximated_values, u_exact, final_time)
        )
    space_steps = np.asarray(space_steps)
    errors = np.asarray(errors)
    return space_steps, errors, convergence_order(space_steps, errors)


def approximate_heat_equation(
    initial_condition,
    boundary_condition_left,
    boundary_condition_right,
    time_values,
    x_values,
    number_of_interior_points,
    mesh_fourier_number,
    time_delta,
    source=None,
) -> NDArray:
    """Approximates the heat equation through the use of the Crank-Nicolson scheme."""
    approximated_values = np.zeros((len(time_values), len(x_values)))
    approximated_values[0, :] = initial_condition(x_values)
    approximated_values[:, 0] = boundary_condition_left(time_values)
    approximated_values[:, -1] = boundary_condition_right(time_values)

    S = heat_construct_S(number_of_interior_points, mesh_fourier_number)
    M = heat_construct_M(number_of_interior_points, mesh_fourier_number)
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


def heat_construct_S(matrix_width, mesh_fourier_number):
    """Constructs the tridagonal matrix S, for the approximation of the heat equation, given a matrix width."""
    diagonal = np.full(
        shape=matrix_width,
        fill_value=1 - mesh_fourier_number,
    )
    lower_diagonal = np.full(
        shape=matrix_width - 1, fill_value=0.5 * mesh_fourier_number
    )
    S = diags([diagonal, lower_diagonal, lower_diagonal], [0, -1, 1], format="csc")
    return S


def heat_construct_M(matrix_width, mesh_fourier_number):
    """Constructs the tridagonal matrix M, for the approximation of the heat equation, given a matrix width."""
    diagonal = np.full(shape=matrix_width, fill_value=1 + mesh_fourier_number)
    lower_diagonal = np.full(
        shape=matrix_width - 1, fill_value=-0.5 * mesh_fourier_number
    )
    M = diags([diagonal, lower_diagonal, lower_diagonal], [0, -1, 1], format="csc")
    return M


def evaluate_empirical_convergence_heat(
    initial_condition,
    boundary_condition_left,
    boundary_condition_right,
    MESH_FOURIER_NUMBER,
    exact_solution,
    kappa,
    final_time,
    initial_number_of_spatial_points=[25, 50, 100, 200, 400],
):
    errors = []
    space_steps = []
    for number_of_spatial_points in initial_number_of_spatial_points:
        space_step = 1 / number_of_spatial_points
        number_of_time_steps = math.ceil(
            final_time * kappa / (MESH_FOURIER_NUMBER * (space_step**2))
        )
        time_delta = final_time / number_of_time_steps
        actual_mesh_fourier_number = kappa * time_delta / space_step**2
        space_steps.append(space_step)
        x_values = np.linspace(start=0, stop=1, num=number_of_spatial_points + 1)
        time_values = np.linspace(
            start=0, stop=final_time, num=number_of_time_steps + 1
        )

        number_of_interior_points = int((1 / space_step) - 1)

        approximated_values = approximate_heat_equation(
            initial_condition,
            boundary_condition_left,
            boundary_condition_right,
            time_values,
            x_values,
            number_of_interior_points,
            actual_mesh_fourier_number,
            time_delta,
        )
        errors.append(
            calculate_error(x_values, approximated_values, exact_solution, final_time)
        )
    space_steps = np.asarray(space_steps)
    errors = np.asarray(errors)
    return space_steps, errors, convergence_order(space_steps, errors)


def evaluate_empirical_convergence(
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
    mesh_fourier_number,
    final_time,
    R,
    initial_number_of_spatial_points=[25, 50, 100, 200, 400],
):
    transport_errors = []
    theta_errors = []
    space_steps = []
    for number_of_spatial_points in initial_number_of_spatial_points:
        space_step = 1 / number_of_spatial_points
        number_of_time_steps = math.ceil(
            final_time * kappa / (mesh_fourier_number * (space_step**2))
        )
        time_delta = final_time / number_of_time_steps
        actual_cfl_number = c * time_delta / space_step
        actual_mesh_fourier_number = kappa * time_delta / (space_step**2)
        space_steps.append(space_step)
        x_values = np.linspace(start=0, stop=1, num=number_of_spatial_points + 1)
        time_values = np.linspace(
            start=0, stop=final_time, num=number_of_time_steps + 1
        )

        number_of_interior_points = int((1 / space_step) - 1)

        transport_values = approximate_transport_equation(
            u_0,
            g0_u,
            time_values,
            x_values,
            number_of_interior_points,
            actual_cfl_number,
        )
        transport_errors.append(
            calculate_error(x_values, transport_values, u_exact, final_time)
        )

        X, T = np.meshgrid(x_values, time_values)
        source_values = compute_heat_source(transport_values, time_values, alpha) + R(
            X, T
        )

        approximated_values = approximate_heat_equation(
            theta_0,
            g0_theta,
            g1_theta,
            time_values,
            x_values,
            number_of_interior_points,
            actual_mesh_fourier_number,
            time_delta,
            source_values,
        )
        theta_errors.append(
            calculate_error(x_values, approximated_values, theta_exact, final_time)
        )
    space_steps = np.asarray(space_steps)
    transport_errors = np.asarray(transport_errors)
    theta_errors = np.asarray(theta_errors)
    return (
        space_steps,
        (transport_errors, theta_errors),
        convergence_order(space_steps, transport_errors),
        convergence_order(space_steps, theta_errors),
    )


if __name__ == "__main__":
    c, alpha, kappa, mesh_fourier_number, final_time = 1.0, 1.0, 1.0, 1.0, 1.0
    u_exact = lambda x, t: np.sin(2 * np.pi * (x - c * t))
    u_0 = lambda x: u_exact(x, 0)
    g0_u = lambda t: u_exact(0, t)

    theta_exact = lambda x, t: np.exp(-t) * np.cos(np.pi * x)
    theta_0 = lambda x: theta_exact(x, 0)
    g0_theta = lambda t: theta_exact(0, t)
    g1_theta = lambda t: theta_exact(1, t)

    def R(x, t):
        return (kappa * np.pi**2 - 1) * np.exp(-t) * np.cos(
            np.pi * x
        ) - 4 * alpha * np.pi**2 * c**2 * np.cos(2 * np.pi * (x - c * t)) ** 2

    _, (_, _), p_u, p_theta = evaluate_empirical_convergence(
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
        mesh_fourier_number,
        final_time,
        R,
    )
    print("u rates:     ", p_u)
    print("theta rates: ", p_theta)
