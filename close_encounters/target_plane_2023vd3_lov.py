"""
# Target plane (B-plane) of the line of variations of 2023 VD3

## Objectives
This script is a version of `target_plane_2023VD3.py` that, instead of a single orbit, propagates all the solutions
along the line of variations (LOV) written by `2023_vd3_estimation_and_lov.py`, and plots their B-plane traces
in the same plot.

Each LOV solution is a different orbit, so it has its own close approach: each one is propagated to the close approach
window, its own closest approach epoch is found, and its B-plane is computed from its own geocentric state at that
epoch, exactly as for the single orbit of `target_plane_2023VD3.py`. The traces are then compared in a common frame:
the B vector of each solution is projected on the axes of the JPL B-plane, computed from the Horizons state, as is
done for the tudat trace in `target_plane_2023VD3.py`. The component of each B vector perpendicular to the JPL B-plane
is printed as a diagnostic of the tilt between the B-planes.

The procedure for each orbit (propagation, close approach search, B-plane computation) and the JPL references (SBDB
close approach data and Horizons states) are the same as in `target_plane_2023VD3.py`, which describes them in detail.
"""

"""
## Import statements
"""


# Standard modules
import os
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tudatpy.data_input.environment_data.sbdb import SBDBquery
from tudatpy.data_input.environment_data.horizons import HorizonsQuery

# Tudat modules
from tudatpy import constants
from tudatpy.data_input.environment_data import spice
from tudatpy.data_input.resource_paths import get_spice_kernel_path
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup, simulator
from tudatpy.estimation import estimation_analysis
from tudatpy.astro import close_encounters, element_conversion, time_representation
from tudatpy.astro.time_representation import DateTime
from tudatpy.math import interpolators
from tudatpy.util import result2array
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


spice.load_standard_kernels()

# Use kernels consistent with what JPL used
spice.load_kernel(os.path.join(get_spice_kernel_path(), "sb441-n16.bsp"))
spice.load_kernel(os.path.join(get_spice_kernel_path(), "gm_de440.tpc"))

asteroid_number = 54402984
asteroid_name = "2023 VD3"
target_body = "Earth"

# Define the date interval to look for close-approaches
close_approaches_start = DateTime(2033, 1, 1)  # TDB
close_approaches_end = DateTime(2034, 12, 30)  # TDB

global_frame_origin = "Sun"
global_frame_orientation = "J2000"

# Folder of this example: the folder of the script, or the working folder when running the notebook
example_folder = Path(__file__).parent if "__file__" in globals() else Path.cwd()
# Line of variations to plot, written by 2023_vd3_estimation_and_lov.py (one JSON file per LOV solution, and
# lov_summary.json): orbit solution ("jpl_published", "neocc_published" or "neocc_unpublished", see
# 2023_vd3_estimation_and_lov.py) and data format ("OBS80" or "ADES") with which it was computed
LOV_SOLUTION = "neocc_published"
#VERSION  = "v2"
LOV_DATA_FORMAT = "OBS80"
lov_solutions_folder = example_folder / f"tudat_lov_solutions_{asteroid_name}_{LOV_SOLUTION}_{LOV_DATA_FORMAT}"

# Refined sampling of the LOV (see "Refined sampling of the LOV" below).
refined_sigma_interval = "auto"
REFINED_HALF_WIDTH_IN_CAPTURE_RADII = 3.0
number_of_refined_solutions = 101

# B-plane coordinates: (B_T, B_R), with the default reference vector of make_b_plane (the -z axis of
# the ICRF). The Öpik coordinates (xi, zeta) are computed separately with compute_opik_coordinates.


"""
## Close approaches from the JPL SBDB
The SBDB close approach data are only used for the JPL references (see `target_plane_2023VD3.py`).
"""
# SBDB query using the close_apporach = True flag
# This allows to get close approach data.
sbdb_query = SBDBquery(str(asteroid_number), full_precision=True, close_approach = True)

# The close approach data are returned in the tudat conventions (SI units, epochs in seconds since J2000 TDB)
wanted_approaches =sbdb_query.get_sbdb_close_approaches_with_bodies(
    body = [target_body],
    start_time=close_approaches_start,
    end_time=close_approaches_end,
    maximum_distance=1e11
)

sbdb_close_approach_epochs = wanted_approaches["epoch"]
sbdb_closest_approach_distances = wanted_approaches["dist"]
print(sbdb_closest_approach_distances)
sbdb_v_inf = wanted_approaches["v_inf"]

print(f"\nClose approaches of {asteroid_name} to {target_body} from the JPL SBDB:")
for date, distance, v_inf_sbdb in zip(wanted_approaches["cd"], sbdb_closest_approach_distances, sbdb_v_inf):
    print(f"  {date} TDB: distance {distance / 1e3:14.1f} km, v_inf {v_inf_sbdb / 1e3:.4f} km/s")



"""
## Read the LOV solutions
Each file has the format of the orbit solution of `2023_vd3_estimation_and_lov.py` (heliocentric ecliptic
elements at the epoch of the JPL orbit solution, the gravitational parameter of the Sun used to compute them, $A_1$ and
$A_2$), and an additional `lov` entry with the index of the solution along the LOV and its $\\sigma_{LOV}$. The
solutions are sorted along the LOV, using `lov_summary.json` when it is available.
"""


def read_lov_solutions(folder):
    """Read the LOV solutions of a folder, sorted by their sigma along the LOV."""
    summary_path = folder / "lov_summary.json"
    if summary_path.exists():
        files = [folder / entry["file"] for entry in json.loads(summary_path.read_text())["solutions"]]
    else:
        files = sorted(folder.glob("lov_*.json"))
    if not files:
        raise FileNotFoundError(f"No LOV solutions found in {folder}")
    solutions = [json.loads(path.read_text()) for path in files]
    return sorted(solutions, key=lambda solution: solution["lov"]["sigma_lov"])


lov_solutions = read_lov_solutions(lov_solutions_folder)
lov_sigmas = np.array([solution["lov"]["sigma_lov"] for solution in lov_solutions])


"""
## Refined sampling of the LOV
The saved LOV solutions are computed with constrained differential corrections, which are too expensive to compute
at the spacing needed on the target plane (about 1000 km, against an Earth capture radius of about 7600 km in 2034,
i.e. about 0.001 sigma_LOV). Between the saved solutions, the LOV is smooth, so that intermediate solutions are
obtained by interpolating their states at the common epoch of the solution files (the epoch of the JPL orbit
solution, 2026), as a function of sigma_LOV:

* Each refined solution is interpolated with a quadratic polynomial in sigma_LOV through the three saved solutions
  closest to it. For the saved solutions around sigma_LOV = -2.25, which are 0.3 sigma (about 41 800 km) apart at the
  epoch of the files, the midpoint of two neighbours deviates from the solution between them by about 4.4 km: this
  curvature of the LOV, which a linear interpolation would neglect (up to about 1 km in position), is reproduced by
  the quadratic one, whose error is of third order in the spacing.
* The Cartesian state is interpolated (not the elements), since it is the state that is propagated. The state at
  the epoch of the files is used, rather than the one at the estimation epoch, so that the refined solutions are
  propagated in exactly the same way as the saved ones.
* The interpolated solutions are not fitted to the observations: they are points of the LOV only to the accuracy of
  the interpolation, which is enough to resolve the Earth on the target plane, but they have no chi-square of their
  own.

The refined solutions are only used for the refined analysis and figure below; the figures of the saved solutions
are unchanged.
"""


def interpolate_lov_solution(solutions, sigma):
    """Solution at sigma_LOV, interpolated with a quadratic in sigma_LOV through the three closest saved solutions."""
    sigmas = np.array([solution["lov"]["sigma_lov"] for solution in solutions])
    if not sigmas.min() <= sigma <= sigmas.max():
        raise ValueError(f"sigma_LOV = {sigma} is outside the saved LOV ({sigmas.min()} to {sigmas.max()})")
    # Three closest saved solutions (sorted by sigma, so that the polynomial fit is well conditioned)
    closest = np.sort(np.argsort(np.abs(sigmas - sigma))[:3])
    states = np.array([solutions[index]["heliocentric_state_j2000"] for index in closest])
    # Quadratic through the three points, one polynomial per state component, in the offset from the middle sigma
    # (which keeps the coefficients of similar size)
    offsets = sigmas[closest] - sigmas[closest[1]]
    coefficients = np.polyfit(offsets, states, 2)
    state = np.array([np.polyval(coefficients[:, component], sigma - sigmas[closest[1]]) for component in range(6)])
    reference = solutions[closest[1]]
    return {
        # The epoch, frame, Sun gravitational parameter and non-gravitational parameters are the same for all
        # saved solutions; they are taken from the closest one
        "epoch_tdb_seconds_since_j2000": reference["epoch_tdb_seconds_since_j2000"],
        "A1": reference["A1"],
        "A2": reference["A2"],
        # Read by initial_state_of_solution instead of the elements, which are not interpolated
        "interpolated_heliocentric_state_j2000": state,
        "lov": {"index": None, "sigma_lov": float(sigma), "interpolated": True},
    }


print(f"\nRead {len(lov_solutions)} LOV solutions from {lov_solutions_folder}, "
      f"sigma_LOV from {lov_sigmas.min():+.2f} to {lov_sigmas.max():+.2f}")



"""
## Environment setup
Same environment as in `target_plane_2023VD3.py`.
"""


planets_and_moon = [
    "Sun",
    "Mercury",
    "Venus",
    "Earth",
    "Moon",
    "Mars",
    "Jupiter",
    "Saturn",
    "Uranus",
    "Neptune",
]

perturbing_asteroids = {
    1: "Ceres",
    2: "Pallas",
    3: "Juno",
    4: "Vesta",
    7: "Iris",
    10: "Hygiea",
    15: "Eunomia",
    16: "Psyche",
    31: "Euphrosyne",
    52: "Europa",
    65: "Cybele",
    87: "Sylvia",
    88: "Thisbe",
    107: "Camilla",
    511: "Davida",
    704: "Interamnia",
}

body_settings = environment_setup.get_default_body_settings(
    planets_and_moon, global_frame_origin, global_frame_orientation
)

for planet in ["Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]:
    barycenter_name = f"{planet} Barycenter"
    body_settings.get(planet).ephemeris_settings = environment_setup.ephemeris.direct_spice(
        global_frame_origin, global_frame_orientation, barycenter_name
    )
    body_settings.get(planet).gravity_field_settings = environment_setup.gravity_field.central_spice(barycenter_name)

for number, name in perturbing_asteroids.items():
    spice_id = str(2000000 + number)
    body_settings.add_empty_settings(name)
    body_settings.get(name).ephemeris_settings = environment_setup.ephemeris.direct_spice(
        global_frame_origin, global_frame_orientation, spice_id
    )
    body_settings.get(name).gravity_field_settings = environment_setup.gravity_field.central_spice(spice_id)

body_settings.add_empty_settings(asteroid_name)

bodies = environment_setup.create_system_of_bodies(body_settings)



"""
## Initial state of each LOV solution
As in `target_plane_2023VD3.py`, the elements are converted to a Cartesian state with the gravitational parameter of
the Sun stored with the solution, and rotated from the J2000 ecliptic frame to the J2000 equatorial frame.
"""


def initial_state_of_solution(solution):
    """Epoch and heliocentric J2000 (equatorial) state of an orbit solution file."""
    epoch = solution["epoch_tdb_seconds_since_j2000"]
    # Refined (interpolated) LOV solutions directly contain their heliocentric J2000 state
    if "interpolated_heliocentric_state_j2000" in solution:
        return epoch, np.asarray(solution["interpolated_heliocentric_state_j2000"], dtype=float)
    elements = solution["elements"]
    eccentricity = elements["eccentricity"]
    state_ecliptic = element_conversion.keplerian_to_cartesian_elementwise(
        gravitational_parameter=solution["sun_gravitational_parameter"],
        semi_major_axis=elements["semi_major_axis"],
        eccentricity=eccentricity,
        inclination=elements["inclination"],
        argument_of_periapsis=elements["argument_of_periapsis"],
        longitude_of_ascending_node=elements["longitude_of_ascending_node"],
        true_anomaly=element_conversion.mean_to_true_anomaly(eccentricity, elements["mean_anomaly"]),
    )
    ecliptic_to_equatorial = spice.compute_rotation_matrix_between_frames(
        "ECLIPJ2000", global_frame_orientation, epoch
    )
    return epoch, np.concatenate(
        [ecliptic_to_equatorial @ state_ecliptic[:3], ecliptic_to_equatorial @ state_ecliptic[3:]]
    )



"""
## Dynamical model and propagation
Same dynamical model and propagation as in `target_plane_2023VD3.py`. The acceleration models are created for each
solution, since $A_1$ and $A_2$ are stored with each solution.
"""


bodies_to_propagate = [asteroid_name]
central_bodies = [global_frame_origin]

dependent_variables_to_save = [
    propagation_setup.dependent_variable.relative_position(asteroid_name, target_body),
    propagation_setup.dependent_variable.relative_velocity(asteroid_name, target_body),
]


def create_acceleration_models(radial_non_gravitational_parameter, yarkovsky_parameter):
    """Acceleration models of the asteroid, with the given non-gravitational parameters A1 and A2 [m/s^2]."""
    acceleration_settings_asteroid = {
        body: [propagation_setup.acceleration.point_mass_gravity()]
        for body in planets_and_moon + list(perturbing_asteroids.values())
    }
    acceleration_settings_asteroid["Sun"] = [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True),
        propagation_setup.acceleration.yarkovsky(yarkovsky_parameter),
    ]
    acceleration_settings_asteroid["Earth"] = [
        propagation_setup.acceleration.spherical_harmonic_gravity(8, 8)
    ]

    def radial_non_gravitational_acceleration(time):
        # Tudat calls custom accelerations with NaN at the start of each state derivative evaluation
        if np.isnan(time):
            return np.zeros(3)
        heliocentric_position = bodies.get(asteroid_name).position - bodies.get("Sun").position
        heliocentric_distance = np.linalg.norm(heliocentric_position)
        return (
                radial_non_gravitational_parameter
                * (constants.ASTRONOMICAL_UNIT / heliocentric_distance) ** 2
                * heliocentric_position / heliocentric_distance
        )

    acceleration_settings_asteroid[asteroid_name] = [
        propagation_setup.acceleration.custom_acceleration(radial_non_gravitational_acceleration)
    ]
    return propagation_setup.create_acceleration_models(
        bodies, {asteroid_name: acceleration_settings_asteroid}, bodies_to_propagate, central_bodies
    )


def propagate_geocentric_state(initial_state, initial_orbit_epoch, acceleration_models, final_epoch,
                               with_variational_equations=False):
    """Propagate from the initial orbit epoch to final_epoch (forward or backward).

    Returns the dependent variables (geocentric state) and, with with_variational_equations, the variational equations
    solver, whose state transition matrices are used to propagate the covariance of the solution (None otherwise).
    """
    direction = 1.0 if final_epoch > initial_orbit_epoch else -1.0
    control_settings = propagation_setup.integrator.step_size_control_custom_blockwise_scalar_tolerance(
        propagation_setup.integrator.standard_cartesian_state_element_blocks,
        1.0E-12, 1.0E-12)

    validation_settings = propagation_setup.integrator.step_size_validation(1, 86400)

    integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
        direction * 3600.0,
        propagation_setup.integrator.CoefficientSets.rkf_78,
        control_settings,
        validation_settings
    )
    termination_settings = propagation_setup.propagator.time_termination(
        final_epoch, terminate_exactly_on_final_condition=True
    )
    propagator_settings = propagation_setup.propagator.translational(
        central_bodies,
        acceleration_models,
        bodies_to_propagate,
        initial_state,
        initial_orbit_epoch,
        integrator_settings,
        termination_settings,
        output_variables=dependent_variables_to_save,
    )
    if not with_variational_equations:
        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagator_settings)
        return dynamics_simulator.propagation_results.dependent_variable_history, None
    # Variational equations of the initial state only: the state transition matrix maps the covariance of the initial
    # state to any epoch of the propagation
    parameter_set = parameters_setup.create_parameter_set(
        parameters_setup.initial_states(propagator_settings, bodies), bodies, propagator_settings
    )
    variational_solver = simulator.create_variational_equations_solver(bodies, propagator_settings, parameter_set)
    return variational_solver.dynamics_simulator.propagation_results.dependent_variable_history, variational_solver


window_start_epoch = close_approaches_start.to_epoch()
window_end_epoch = close_approaches_end.to_epoch()


def geocentric_state_history_of_solution(solution):
    """Geocentric state history of a solution over the close approach window, sorted by epoch.

    For a solution with a covariance (in the files of 2023_vd3_estimation_and_lov.py, only the nominal one), the
    variational equations are integrated as well, and the variational equations solvers are returned with the interval
    they cover, as a list of (first epoch, last epoch, solver).
    """
    with_variational_equations = "covariance_heliocentric_state_j2000" in solution
    variational_solvers = list()
    initial_orbit_epoch, initial_state = initial_state_of_solution(solution)
    acceleration_models = create_acceleration_models(solution["A1"], solution["A2"])
    final_epochs = list()
    if initial_orbit_epoch < window_end_epoch:
        final_epochs.append(window_end_epoch)  # forward
    if initial_orbit_epoch > window_start_epoch:
        final_epochs.append(window_start_epoch)  # backward
    history = dict()
    for final_epoch in final_epochs:
        propagated_history, variational_solver = propagate_geocentric_state(
            initial_state, initial_orbit_epoch, acceleration_models, final_epoch, with_variational_equations
        )
        history.update(propagated_history)
        if variational_solver is not None:
            variational_solvers.append((min(propagated_history), max(propagated_history), variational_solver))
    # Sort by epoch: the local minimum search assumes neighbouring rows are neighbouring epochs
    return dict(sorted(history.items())), variational_solvers


"""
## Close approaches of each solution
As in `target_plane_2023VD3.py`: local minima of the geocentric distance within the time window, refined with a
bounded scalar minimisation on an 8th order Lagrange interpolation of the geocentric state.
"""


def find_close_approaches(geocentric_state_history):
    """Interpolator of the geocentric state, and epochs of the local minima of the geocentric distance in the window."""
    state_array = result2array(geocentric_state_history)
    epochs = state_array[:, 0]
    distances = np.linalg.norm(state_array[:, 1:4], axis=1)
    interpolator = interpolators.create_one_dimensional_vector_interpolator(
        geocentric_state_history, interpolators.lagrange_interpolation(8)
    )

    def geocentric_distance(epoch):
        return np.linalg.norm(interpolator.interpolate(epoch)[:3])

    in_time_window = (epochs >= window_start_epoch) & (epochs <= window_end_epoch)
    is_local_minimum = np.zeros_like(distances, dtype=bool)
    is_local_minimum[1:-1] = (distances[1:-1] < distances[:-2]) & (distances[1:-1] < distances[2:])
    close_approach_epochs = np.array([
        minimize_scalar(
            geocentric_distance,
            bounds=(epochs[index - 1], epochs[index + 1]),
            method="bounded",
            options={"xatol": 1.0e-3},
        ).x
        for index in np.flatnonzero(is_local_minimum & in_time_window)
    ])
    return interpolator, close_approach_epochs



"""
## B-plane computation
Same B-plane computation as in `target_plane_2023VD3.py`, which describes it in detail.
"""


earth_gravitational_parameter = bodies.get(target_body).gravitational_parameter


def compute_b_plane(geocentric_state):
    """B-plane of a hyperbolic geocentric state, with the default reference vector (-z axis of the ICRF)."""
    b_plane = close_encounters.make_b_plane(geocentric_state, earth_gravitational_parameter)
    return {
        "distance": np.linalg.norm(geocentric_state[:3]),
        "v_inf": b_plane.asymptotic_velocity,
        "B": b_plane.impact_parameter,
        "b_plane": b_plane,
    }


# Names of the B-plane coordinates for the printout, and symbols for the plots
coordinate_names = ("B_T", "B_R")
coordinate_symbols = ("B_T", "B_R")


def selected_coordinates(trace):
    """B-plane coordinates (B_T, B_R) of a trace, in its own B-plane frame."""
    return np.array([trace["b_plane"].b_t, trace["b_plane"].b_r])


def coordinates_in_frame(b_vector, reference_trace):
    """B-plane coordinates (B_T, B_R) of a B vector, projected on the axes of a reference B-plane."""
    return (reference_trace["b_plane"].rotation_matrix_to_b_plane_frame @ b_vector)[:2]


"""
### Öpik coordinates with `compute_opik_coordinates`
As in `target_plane_2023VD3.py`, the Öpik coordinates $(\\xi, \\zeta)$ of each trace are computed with
`close_encounters.compute_opik_coordinates`, from the geocentric state, the gravitational parameter of the Earth and
the heliocentric state of the Earth (Valsecchi et al. 2003, with the transverse direction of motion of the Earth).
Each trace is given in its own Öpik frame, defined by its own incoming asymptote and the state of the Earth at its own
closest approach epoch, as returned by the function (not projected on the axes of the JPL trace).
"""


def earth_heliocentric_state(epoch):
    """Heliocentric state of the Earth (not of the Earth-Moon barycentre), in the global frame orientation [m, m/s]."""
    return spice.get_body_cartesian_state_at_epoch(target_body, "Sun", global_frame_orientation, "NONE", epoch)


def b_plane_covariance(geocentric_state, relative_acceleration, state_covariance, b_plane, reference_trace):
    """Covariance of the B-plane coordinates (B_T, B_R) of a trace, on the axes of a reference B-plane [m^2].

    The covariance of the geocentric state at the close approach (equal to the covariance of the heliocentric state,
    since the ephemeris of the Earth is not uncertain) is mapped on the B-plane with the partials J M of Farnocchia et
    al. (2019, Eq. 30): M accounts for the shift of the close approach epoch of the varied trajectories, and J are the
    partials of the B vector projected on the fixed axes of the B-plane of the trace (Eq. 22). The resulting ellipse
    is then expressed on the axes of the reference (JPL) B-plane, the common frame of all traces, by projecting the
    axes of the B-plane of the trace on it. This neglects the small tilt between the two B-planes.
    """
    variation_matrix = close_encounters.compute_close_approach_state_variation_matrix(
        geocentric_state, relative_acceleration
    )
    partials = close_encounters.compute_b_plane_coordinates_partials(
        geocentric_state, earth_gravitational_parameter, use_nominal_b_plane_axes=True
    ) @ variation_matrix
    covariance_on_own_axes = partials @ state_covariance @ partials.T
    # Components of the (T, R) axes of the B-plane of the trace on the (T, R) axes of the reference B-plane
    own_axes_on_reference_axes = (
        reference_trace["b_plane"].rotation_matrix_to_b_plane_frame[:2]
        @ np.column_stack([b_plane["b_plane"].t_unit_vector, b_plane["b_plane"].r_unit_vector])
    )
    return own_axes_on_reference_axes @ covariance_on_own_axes @ own_axes_on_reference_axes.T


# Time step of the central differences of the interpolated geocentric velocity giving the relative acceleration
ACCELERATION_DIFFERENCE_STEP = 60.0  # s


def relative_acceleration_at(geocentric_state_interpolator, epoch):
    """Acceleration of the asteroid relative to the Earth, including all accelerations of the dynamical model [m/s^2]."""
    step = ACCELERATION_DIFFERENCE_STEP
    return (np.asarray(geocentric_state_interpolator.interpolate(epoch + step))[3:]
            - np.asarray(geocentric_state_interpolator.interpolate(epoch - step))[3:]) / (2.0 * step)


def propagated_state_covariance(initial_covariance, variational_solvers, epoch):
    """Covariance of the state at epoch, propagated with the state transition matrix of the solver covering it."""
    for first_epoch, last_epoch, variational_solver in variational_solvers:
        if first_epoch <= epoch <= last_epoch:
            propagated = estimation_analysis.propagate_covariance(
                initial_covariance, variational_solver.state_transition_interface, [float(epoch)]
            )
            return np.asarray(list(propagated.values())[0])
    raise RuntimeError(f"No propagation with variational equations covers the epoch {epoch}")


def ellipse_parameters(covariance):
    """1-sigma semi-major and semi-minor axes [m], and unit vector of the semi-major axis, of a 2x2 covariance."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    return np.sqrt(eigenvalues[1]), np.sqrt(eigenvalues[0]), eigenvectors[:, 1]


def ellipse_points(covariance, center, number_of_sigmas, number_of_points=20001):
    """Points of the number_of_sigmas covariance ellipse around center (2 x number_of_points array)."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    angles = np.linspace(0.0, 2.0 * np.pi, number_of_points)
    unit_circle = np.vstack([np.cos(angles), np.sin(angles)])
    return np.asarray(center)[:, None] + number_of_sigmas * eigenvectors @ (
        np.sqrt(np.clip(eigenvalues, 0.0, None))[:, None] * unit_circle
    )


def linear_impact_probability(covariance, center, capture_radius, number_of_points=20001):
    """Probability that a trace falls inside the capture cross section, for a Gaussian distribution on the B-plane.

    The distribution has mean center and covariance covariance (linear mapping of the orbit uncertainty). In the frame
    of the principal axes of the covariance, the two coordinates are independent: the probability is integrated
    numerically along the major axis, and analytically (normal cumulative distribution) along the minor axis, across
    the chord of the capture cross section, centred on the origin of the B-plane.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    sigma_minor, sigma_major = np.sqrt(np.clip(eigenvalues, 0.0, None))
    center_minor, center_major = eigenvectors.T @ np.asarray(center)
    major = np.linspace(-capture_radius, capture_radius, number_of_points)
    half_chord = np.sqrt(np.clip(capture_radius ** 2 - major ** 2, 0.0, None))
    density_major = np.exp(-0.5 * ((major - center_major) / sigma_major) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_major)
    probability_minor = ndtr((half_chord - center_minor) / sigma_minor) - ndtr((-half_chord - center_minor) / sigma_minor)
    return np.trapezoid(density_major * probability_minor, major) if hasattr(np, "trapezoid") else np.trapz(
        density_major * probability_minor, major)


def compute_opik(geocentric_state, epoch):
    """Öpik coordinates (xi, zeta) [m] of a geocentric state at epoch, with compute_opik_coordinates."""
    return np.asarray(close_encounters.compute_opik_coordinates(
        geocentric_state, earth_gravitational_parameter, earth_heliocentric_state(epoch)
    ))




"""
## JPL references
SBDB-only traces (circle of radius $B$ from the SBDB distance and velocity at infinity) and JPL traces from the
Horizons states, as in `target_plane_2023VD3.py`.
"""


sbdb_impact_parameters = sbdb_closest_approach_distances * np.sqrt(
    1.0 + 2.0 * earth_gravitational_parameter / (sbdb_closest_approach_distances * sbdb_v_inf**2)
)

horizons_query = HorizonsQuery(
    query_id=asteroid_name,
    query_type="smallbody",
    location=f"500@{spice.convert_body_name_to_naif_id(target_body)}",
    epoch_list=sbdb_close_approach_epochs,
)
# One row per epoch: [epoch (s since J2000 TDB), x, y, z (m), vx, vy, vz (m/s)], with ICRF axes


def horizons_cartesian_states(query, frame_orientation="J2000"):
    """Horizons states as an n x 7 array [epoch (s since J2000 TDB), x, y, z (m), vx, vy, vz (m/s)].

    Same output as HorizonsQuery.cartesian, which cannot be used here for epochs after the end of tudat's leap
    second table (e.g. the 2034 close approach): besides the TDB epochs, it adds a UTC epoch column to the table, and
    the TDB to UTC conversion needs the number of leap seconds (TAI - UTC) at that epoch. Leap seconds are announced
    only about six months in advance, so they are unknown for future epochs, and tudat raises
    "Provided calendar date cannot properly give Delta AT" instead of extrapolating them (tudatpy issue #1098, fixed
    in the same way in tudatpy on the branch fix/horizons_mpc_leapseconds_bug).

    The UTC epochs are not needed: the epochs of a Horizons vector table are given in TDB (column datetime_jd, Julian
    day in TDB), which is also the time scale of tudat. Converting them to seconds since J2000 TDB is therefore a pure
    change of units, (JD - 2451545.0) * 86400 s, without any time scale conversion and hence without leap seconds.
    """
    # Raw Horizons vector table, as returned by astroquery: epochs as Julian days (TDB), positions in au, velocities
    # in au/day, in the requested frame orientation and relative to the location of the query
    table = query.vectors(frame_orientation=frame_orientation).to_pandas()
    # TDB Julian day -> seconds since J2000 TDB: change of units only, no leap seconds involved. The resolution of a
    # Julian day stored as a double is about 40 microseconds, the same as in HorizonsQuery.cartesian.
    epochs = [time_representation.julian_day_to_seconds_since_epoch(float(julian_day))
              for julian_day in table["datetime_jd"]]
    # au and au/day -> m and m/s, with the same constants as HorizonsQuery.cartesian
    positions = table[["x", "y", "z"]].to_numpy(dtype=float) * constants.ASTRONOMICAL_UNIT
    velocities = table[["vx", "vy", "vz"]].to_numpy(dtype=float) * constants.ASTRONOMICAL_UNIT / constants.JULIAN_DAY
    return np.column_stack([epochs, positions, velocities])


horizons_states = horizons_cartesian_states(horizons_query)

jpl_b_planes = [
    compute_b_plane(state[1:])
    for state in horizons_states
]
# Öpik coordinates of the JPL traces, from the Horizons states at the SBDB close approach epochs
jpl_opik_coordinates = [compute_opik(state[1:], state[0]) for state in horizons_states]



"""
## B-plane traces of the LOV solutions
For each solution and each SBDB close approach, the close approach of the solution closest in time is taken, and its
B-plane is computed at its own epoch. Its B vector is projected on the axes of the JPL B-plane of that close approach,
which is the common frame of all the traces.
"""


earth_radius = spice.get_average_radius(target_body)

def traces_of_solution(solution):
    """B-plane traces of a solution at each SBDB close approach, in the JPL B-plane frame of that close approach."""
    geocentric_state_history, variational_solvers = geocentric_state_history_of_solution(solution)
    geocentric_state_interpolator, tudat_close_approach_epochs = find_close_approaches(geocentric_state_history)
    if tudat_close_approach_epochs.size == 0:
        raise RuntimeError(f"No close approach found in the window for LOV solution "
                           f"sigma_LOV = {solution['lov']['sigma_lov']:+.4f}")
    traces = list()
    for index_sbdb, sbdb_epoch in enumerate(sbdb_close_approach_epochs):
        tudat_epoch = tudat_close_approach_epochs[np.argmin(np.abs(tudat_close_approach_epochs - sbdb_epoch))]
        geocentric_state = geocentric_state_interpolator.interpolate(tudat_epoch)
        trace = compute_b_plane(geocentric_state)
        # Öpik coordinates (xi, zeta) of the trace, in its own Öpik frame
        trace["opik_coordinates"] = compute_opik(geocentric_state, tudat_epoch)
        jpl_trace = jpl_b_planes[index_sbdb]
        trace["epoch"] = tudat_epoch
        trace["index"] = solution["lov"]["index"]
        trace["sigma_lov"] = solution["lov"]["sigma_lov"]
        trace["coordinates_in_jpl_frame"] = coordinates_in_frame(trace["b_plane"].b_vector, jpl_trace)
        trace["out_of_jpl_plane"] = np.dot(
            trace["b_plane"].b_vector - jpl_trace["b_plane"].b_vector, jpl_trace["b_plane"].s_unit_vector
        )
        # Covariance of the trace on the axes of the JPL B-plane (nominal solution only)
        trace["covariance_in_jpl_frame"] = None
        if variational_solvers:
            trace["covariance_in_jpl_frame"] = b_plane_covariance(
                geocentric_state,
                relative_acceleration_at(geocentric_state_interpolator, tudat_epoch),
                propagated_state_covariance(
                    np.asarray(solution["covariance_heliocentric_state_j2000"]), variational_solvers, tudat_epoch
                ),
                trace,
                jpl_trace,
            )
        traces.append(trace)
    return traces


# lov_traces[index_sbdb][index_solution]: B-plane trace of a saved solution at a close approach
lov_traces = [list() for _ in sbdb_close_approach_epochs]
for index_solution, solution in enumerate(lov_solutions):
    print(f"\nLOV solution {solution['lov']['index']:+d} (sigma_LOV = {solution['lov']['sigma_lov']:+.2f}), "
          f"{index_solution + 1} of {len(lov_solutions)}")
    for index_sbdb, trace in enumerate(traces_of_solution(solution)):
        lov_traces[index_sbdb].append(trace)

"""
### Automatic choice of the refined interval
With refined_sigma_interval = "auto", the interval is chosen from the traces of the saved solutions, so that it
follows the LOV that is read (for 2023 VD3 in 2034, the passage close to the Earth is at sigma_LOV of about -2.35 with
the ADES data and about -1.55 with the 80-column data of the same solution).

* For each pair of consecutive saved solutions, the LOV between them is approximated by the straight segment joining
  their traces on the B-plane (the tilt column of the table below shows that the LOV bends by at most a few
  thousand km over its whole length, i.e. negligibly over the 0.3 sigma between two saved solutions).
* The point of the segment closest to the Earth (the origin of the B-plane) is found by projecting the origin on it,
  P(t) = P1 + t (P2 - P1), t* = -P1 . (P2 - P1) / |P2 - P1|^2, clipped to [0, 1]. Since the saved solutions are
  equally spaced in sigma_LOV and the trace moves at a nearly constant rate along the LOV, sigma_LOV is linear in t:
  sigma* = sigma1 + t* (sigma2 - sigma1).
* The segment with the smallest distance to the Earth gives the centre sigma* of the interval. Its half width is
  REFINED_HALF_WIDTH_IN_CAPTURE_RADII capture radii, converted to sigma_LOV with the length of the segment per sigma,
  so that the refined solutions cover the whole chord of the capture cross section (if the LOV crosses it) with a
  margin. The interval is clipped to the saved LOV, outside which interpolate_lov_solution cannot be used.
* With several close approaches, the interval spans the intervals of all of them.

The estimate sigma* is only used to place the interval: the minimum distance and the part of the LOV inside the
capture cross section are computed from the refined solutions, which are propagated.
"""


def automatic_refined_sigma_interval(traces, half_width_in_capture_radii):
    """Interval of sigma_LOV around the closest passage of the LOV to the Earth, from the traces of the saved solutions."""
    sigmas = np.array([trace["sigma_lov"] for trace in traces])
    order = np.argsort(sigmas)
    sigmas = sigmas[order]
    points = np.array([traces[index]["coordinates_in_jpl_frame"] for index in order])
    best = None
    for index in range(len(sigmas) - 1):
        start, direction = points[index], points[index + 1] - points[index]
        t = np.clip(-np.dot(start, direction) / np.dot(direction, direction), 0.0, 1.0)
        distance = np.linalg.norm(start + t * direction)
        if best is None or distance < best["distance"]:
            sigma_step = sigmas[index + 1] - sigmas[index]
            best = {
                "distance": distance,
                "sigma": sigmas[index] + t * sigma_step,
                "length_per_sigma": np.linalg.norm(direction) / sigma_step,
                "capture_radius": close_encounters.compute_capture_radius(
                    earth_radius, earth_gravitational_parameter, traces[order[index]]["v_inf"]),
            }
    half_width = half_width_in_capture_radii * best["capture_radius"] / best["length_per_sigma"]
    interval = (max(best["sigma"] - half_width, sigmas[0]), min(best["sigma"] + half_width, sigmas[-1]))
    return interval, best


if refined_sigma_interval == "auto":
    intervals = list()
    for index_sbdb, traces in enumerate(lov_traces):
        interval, closest = automatic_refined_sigma_interval(traces, REFINED_HALF_WIDTH_IN_CAPTURE_RADII)
        print(f"\nClose approach {wanted_approaches['cd'][index_sbdb]}: the saved LOV passes closest to the Earth at "
              f"sigma_LOV ~ {closest['sigma']:+.4f}, B ~ {closest['distance'] / 1e3:.1f} km (straight segments "
              f"between the saved traces; capture radius {closest['capture_radius'] / 1e3:.1f} km, "
              f"{closest['length_per_sigma'] / 1e3:.1f} km per sigma_LOV)")
        intervals.append(interval)
    refined_sigma_interval = (min(interval[0] for interval in intervals), max(interval[1] for interval in intervals))
    print(f"Automatic refined interval: sigma_LOV from {refined_sigma_interval[0]:+.4f} to "
          f"{refined_sigma_interval[1]:+.4f}")

if refined_sigma_interval is not None:
    refined_sigmas = np.linspace(*refined_sigma_interval, number_of_refined_solutions)
    refined_lov_solutions = [interpolate_lov_solution(lov_solutions, sigma) for sigma in refined_sigmas]
    step = f"step {np.diff(refined_sigmas).mean():.2e}" if refined_sigmas.size > 1 else "a single solution"
    print(f"Interpolated {len(refined_lov_solutions)} refined LOV solutions, sigma_LOV from "
          f"{refined_sigmas[0]:+.4f} to {refined_sigmas[-1]:+.4f} ({step})")
else:
    refined_lov_solutions = list()

# refined_lov_traces[index_sbdb][index_solution]: same, for the refined (interpolated) solutions. Each one is
# propagated and processed exactly as a saved solution, with its own close approach epoch.
refined_lov_traces = [list() for _ in sbdb_close_approach_epochs]
for index_solution, solution in enumerate(refined_lov_solutions):
    if index_solution % 20 == 0 or index_solution == len(refined_lov_solutions) - 1:
        print(f"Refined LOV solution {index_solution + 1} of {len(refined_lov_solutions)} "
              f"(sigma_LOV = {solution['lov']['sigma_lov']:+.4f})", flush=True)
    for index_sbdb, trace in enumerate(traces_of_solution(solution)):
        refined_lov_traces[index_sbdb].append(trace)

close_approaches = list()
for index_sbdb, sbdb_epoch in enumerate(sbdb_close_approach_epochs):
    close_approaches.append({
        "sbdb_date": wanted_approaches["cd"][index_sbdb],
        "sbdb_epoch": sbdb_epoch,
        "sbdb_distance": sbdb_closest_approach_distances[index_sbdb],
        "sbdb_v_inf": sbdb_v_inf[index_sbdb],
        "sbdb_B": sbdb_impact_parameters[index_sbdb],
        "jpl": jpl_b_planes[index_sbdb],
        "jpl_coordinates": selected_coordinates(jpl_b_planes[index_sbdb]),
        "jpl_opik": jpl_opik_coordinates[index_sbdb],
        "lov": lov_traces[index_sbdb],
        "refined_lov": refined_lov_traces[index_sbdb],
        "nominal_covariance": None,
    })

for close_approach in close_approaches:
    jpl = close_approach["jpl"]
    print(f"\nClose approach of {close_approach['sbdb_date']} TDB (SBDB), LOV traces in the JPL B-plane frame")
    print(f"  JPL (Horizons): distance {jpl['distance'] / 1e3:.4f} km, B {jpl['B'] / 1e3:.4f} km, "
          f"{coordinate_names[0]} {close_approach['jpl_coordinates'][0] / 1e3:.4f} km, "
          f"{coordinate_names[1]} {close_approach['jpl_coordinates'][1] / 1e3:.4f} km")
    print(f"  {'index':>5} {'sigma_LOV':>9} {'t_CA - t_JPL [s]':>17} {'distance [km]':>15} {'B [km]':>13} "
          f"{coordinate_names[0] + ' [km]':>14} {coordinate_names[1] + ' [km]':>14} {'to JPL [km]':>12} "
          f"{'tilt [km]':>10}")
    for trace in close_approach["lov"]:
        difference = trace["coordinates_in_jpl_frame"] - close_approach["jpl_coordinates"]
        print(f"  {trace['index']:+5d} {trace['sigma_lov']:+9.2f} {trace['epoch'] - close_approach['sbdb_epoch']:17.3f} "
              f"{trace['distance'] / 1e3:15.4f} {trace['B'] / 1e3:13.4f} "
              f"{trace['coordinates_in_jpl_frame'][0] / 1e3:14.4f} {trace['coordinates_in_jpl_frame'][1] / 1e3:14.4f} "
              f"{np.linalg.norm(difference) / 1e3:12.4f} {trace['out_of_jpl_plane'] / 1e3:10.4f}")

    # Refined solutions: closest passage of the LOV to the Earth, and part of the LOV inside the capture cross section
    # (B smaller than the capture radius, computed with the velocity at infinity of each solution)
    refined = close_approach["refined_lov"]
    if refined:
        refined_sigmas_ca = np.array([trace["sigma_lov"] for trace in refined])
        refined_b = np.array([trace["B"] for trace in refined])
        refined_capture_radii = np.array([
            close_encounters.compute_capture_radius(earth_radius, earth_gravitational_parameter, trace["v_inf"])
            for trace in refined
        ])
        inside = refined_b < refined_capture_radii
        closest = int(np.argmin(refined_b))
        print(f"  Refined LOV ({len(refined)} solutions, sigma_LOV {refined_sigmas_ca[0]:+.4f} to "
              f"{refined_sigmas_ca[-1]:+.4f}): minimum B = {refined_b[closest] / 1e3:.1f} km at sigma_LOV = "
              f"{refined_sigmas_ca[closest]:+.5f} (capture radius {refined_capture_radii[closest] / 1e3:.1f} km)")
        if inside.any():
            print(f"  {inside.sum()} refined solutions inside the capture cross section, sigma_LOV from "
                  f"{refined_sigmas_ca[inside].min():+.5f} to {refined_sigmas_ca[inside].max():+.5f}")
        else:
            print("  No refined solution inside the capture cross section")

    # Covariance of the nominal solution mapped on the B-plane, compared with the LOV traces. In the linear
    # approximation, and for an elongated uncertainty region, the LOV maps on the semi-major axis of the ellipse,
    # and the traces are one semi-major axis apart per sigma_LOV.
    nominal_trace = min(close_approach["lov"], key=lambda trace: abs(trace["sigma_lov"]))
    close_approach["nominal_covariance"] = nominal_trace["covariance_in_jpl_frame"]
    if close_approach["nominal_covariance"] is None:
        print("  No covariance in the nominal LOV solution file: the covariance is not mapped on the B-plane")
        continue
    semi_major, semi_minor, major_axis = ellipse_parameters(close_approach["nominal_covariance"])
    lov_sigmas_ca = np.array([trace["sigma_lov"] for trace in close_approach["lov"]])
    lov_coordinates = np.array([trace["coordinates_in_jpl_frame"] for trace in close_approach["lov"]])
    # Straight line fitted through the LOV traces, as a function of sigma_LOV: its slope is the displacement per sigma
    lov_slope = np.polyfit(lov_sigmas_ca, lov_coordinates, 1)[0]
    lov_angle = np.degrees(np.arccos(min(abs(lov_slope @ major_axis) / np.linalg.norm(lov_slope), 1.0)))
    nominal_capture_radius = close_encounters.compute_capture_radius(
        earth_radius, earth_gravitational_parameter, nominal_trace["v_inf"]
    )
    earth_offset = -nominal_trace["coordinates_in_jpl_frame"]
    print("  Covariance of the nominal solution on the B-plane (JPL frame):")
    print(f"    1-sigma semi-major axis {semi_major / 1e3:.1f} km, semi-minor axis {semi_minor / 1e3:.3f} km "
          f"(ratio {semi_major / semi_minor:.3e})")
    print(f"    LOV (straight line fitted through the saved traces): {np.linalg.norm(lov_slope) / 1e3:.1f} km per sigma_LOV,"
          f" i.e. {np.linalg.norm(lov_slope) / semi_major:.5f} semi-major axes; angle with the semi-major axis "
          f"{lov_angle:.4f} deg")
    print(f"    Centre of the Earth: {np.sqrt(earth_offset @ np.linalg.solve(close_approach['nominal_covariance'], earth_offset)):.3f}"
          f" sigma from the nominal trace (linear)")
    print(f"    Linear impact probability (Gaussian on the B-plane, capture radius {nominal_capture_radius / 1e3:.1f} km): "
          f"{linear_impact_probability(close_approach['nominal_covariance'], nominal_trace['coordinates_in_jpl_frame'], nominal_capture_radius):.3e}")



"""
## Visualisation
One B-plane per close approach, in thousands of kilometres, in the coordinates $(B_T, B_R)$,
as in `target_plane_2023VD3.py`. The LOV traces are coloured by their $\\sigma_{LOV}$ and joined in the order of the LOV;
the nominal solution ($\\sigma_{LOV} = 0$) is marked with a star. The inset shows the LOV traces relative to the JPL
trace, in kilometres, with the arc of the SBDB-only circle. If the nominal LOV solution file contains the covariance,
the 1-sigma (solid) and 3-sigma (dashed) ellipses of the covariance of the nominal solution mapped on the B-plane are
drawn around the nominal trace: in the linear approximation, the LOV runs along the semi-major axis of the ellipse,
and the traces at sigma_LOV = +-1 and +-3 lie on the 1-sigma and 3-sigma ellipses.

A second figure shows, against $\\sigma_{LOV}$, the offsets of the LOV traces from the JPL trace and their close approach
epochs, and the distance of each trace from the straight line fitted through all of them: if the map from the LOV to
the B-plane is linear, the traces lie on a straight line, equally spaced in $\\sigma_{LOV}$.
"""


def circle_points(radius, tolerance=1.0, maximum_number_of_points=2_000_000):
    """Points of a circle [m], sampled so that the drawn polygon deviates from the circle by at most `tolerance` [m].

    A coarse sampling would draw each chord inside the circle by up to radius * (1 - cos(pi / n)): for the SBDB-only
    trace (radius of about 48 000 km), 720 segments would deviate by about 0.5 km, more than the distance between
    the traces, so that the circle would appear on the wrong side of them when zooming in.
    """
    number_of_points = int(np.ceil(np.pi / np.arccos(1.0 - min(tolerance / radius, 1.0)))) + 1
    angles = np.linspace(0.0, 2.0 * np.pi, min(max(number_of_points, 361), maximum_number_of_points))
    return radius * np.cos(angles), radius * np.sin(angles)


colormap = plt.get_cmap("coolwarm")
color_norm = plt.Normalize(vmin=min(lov_sigmas.min(), -1e-12), vmax=max(lov_sigmas.max(), 1e-12))

fig, axes = plt.subplots(1, len(close_approaches), figsize=(6.5 * len(close_approaches), 7.5), squeeze=False)
for ax, close_approach in zip(axes[0], close_approaches):
    traces = close_approach["lov"]
    coordinates = np.array([trace["coordinates_in_jpl_frame"] for trace in traces])
    sigmas = np.array([trace["sigma_lov"] for trace in traces])
    nominal = int(np.argmin(np.abs(sigmas)))
    capture_radius = close_encounters.compute_capture_radius(
        earth_radius, earth_gravitational_parameter, traces[nominal]["v_inf"]
    )

    earth_x, earth_y = circle_points(earth_radius)
    ax.fill(earth_x / 1e6, earth_y / 1e6, color="tab:blue", alpha=0.6, label=target_body)
    ax.plot(
        *(coordinate / 1e6 for coordinate in circle_points(capture_radius)),
        color="tab:blue",
        linewidth=0.8,
        label="Capture cross section",
    )
    ax.plot(
        *(coordinate / 1e6 for coordinate in circle_points(close_approach["sbdb_B"])),
        color="tab:green",
        linestyle="--",
        label="SBDB-only trace ($B$ from distance and $v_\\infty$)",
    )
    ax.scatter(
        close_approach["jpl_coordinates"][0] / 1e6,
        close_approach["jpl_coordinates"][1] / 1e6,
        facecolors="none",
        edgecolors="black",
        marker="o",
        s=160,
        zorder=3,
        label="JPL trace (Horizons state)",
    )
    ax.plot(coordinates[:, 0] / 1e6, coordinates[:, 1] / 1e6, color="grey", linewidth=0.8, zorder=3)
    scatter = ax.scatter(
        coordinates[:, 0] / 1e6,
        coordinates[:, 1] / 1e6,
        c=sigmas,
        cmap=colormap,
        norm=color_norm,
        s=25,
        zorder=4,
        label=f"LOV traces (${coordinate_symbols[0]}$, ${coordinate_symbols[1]}$)",
    )
    ax.scatter(
        coordinates[nominal, 0] / 1e6,
        coordinates[nominal, 1] / 1e6,
        color="black",
        marker="*",
        s=120,
        zorder=5,
        label="Nominal solution",
    )
    # 1-sigma (solid) and 3-sigma (dashed) covariance ellipses of the nominal solution
    nominal_ellipses = list()
    if close_approach["nominal_covariance"] is not None:
        for number_of_sigmas, linestyle in ((1.0, "-"), (3.0, "--")):
            ellipse = ellipse_points(close_approach["nominal_covariance"], coordinates[nominal], number_of_sigmas)
            nominal_ellipses.append((number_of_sigmas, linestyle, ellipse))
            ax.plot(ellipse[0] / 1e6, ellipse[1] / 1e6, color="black", linestyle=linestyle, linewidth=0.9, zorder=3,
                    label=f"{number_of_sigmas:.0f}$\\sigma$ covariance ellipse of the nominal solution")
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.axvline(0.0, color="grey", linewidth=0.5)
    ax.set_aspect("equal")
    plot_limit = max([1.3 * max(max(trace["B"] for trace in traces), close_approach["sbdb_B"])]
                     + [1.05 * np.abs(ellipse).max() for _, _, ellipse in nominal_ellipses]) / 1e6
    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_xlabel(f"${coordinate_symbols[0]}$ [$10^3$ km]")
    ax.set_ylabel(f"${coordinate_symbols[1]}$ [$10^3$ km]")
    ax.set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}\n"
                 f"{len(traces)} LOV solutions, $\\sigma_{{LOV}}$ from {sigmas.min():+.2f} to {sigmas.max():+.2f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    fig.colorbar(scatter, ax=ax, shrink=0.6, label="$\\sigma_{LOV}$")

    # Inset: LOV traces relative to the JPL trace, in km
    jpl_b_t, jpl_b_r = close_approach["jpl_coordinates"]
    offsets = (coordinates - close_approach["jpl_coordinates"]) / 1e3
    # Square window containing all the LOV traces and the JPL trace (the origin), with a 10% margin on each side
    framed_points = np.vstack([offsets, np.zeros((1, 2))])
    inset_center = 0.5 * (framed_points.min(axis=0) + framed_points.max(axis=0))
    inset_half_width = 0.6 * max(np.ptp(framed_points, axis=0).max(), 0.1)

    # Arc of the SBDB-only circle that falls within the inset
    jpl_angle = np.arctan2(jpl_b_r, jpl_b_t)
    arc_half_angle = 2.0 * (inset_half_width + np.linalg.norm(inset_center)) * 1e3 / close_approach["sbdb_B"]
    arc_angles = np.linspace(jpl_angle - arc_half_angle, jpl_angle + arc_half_angle, 401)

    # Place the inset in the quadrant opposite to the traces
    ax_inset = ax.inset_axes([0.56 if jpl_b_t < 0.0 else 0.06, 0.56 if jpl_b_r < 0.0 else 0.06, 0.4, 0.4])
    ax_inset.plot(
        (close_approach["sbdb_B"] * np.cos(arc_angles) - jpl_b_t) / 1e3,
        (close_approach["sbdb_B"] * np.sin(arc_angles) - jpl_b_r) / 1e3,
        color="tab:green",
        linestyle="--",
    )
    ax_inset.scatter(0.0, 0.0, facecolors="none", edgecolors="black", marker="o", s=100, zorder=3)
    ax_inset.plot(offsets[:, 0], offsets[:, 1], color="grey", linewidth=0.8, zorder=3)
    ax_inset.scatter(offsets[:, 0], offsets[:, 1], c=sigmas, cmap=colormap, norm=color_norm, s=15, zorder=4)
    ax_inset.scatter(*offsets[nominal], color="black", marker="*", s=60, zorder=5)
    ax_inset.set_aspect("equal")
    ax_inset.set_xlim(inset_center[0] - inset_half_width, inset_center[0] + inset_half_width)
    ax_inset.set_ylim(inset_center[1] - inset_half_width, inset_center[1] + inset_half_width)
    ax_inset.set_title(f"LOV $-$ JPL: nominal {np.linalg.norm(offsets[nominal]):.1f} km, "
                       f"spread {np.linalg.norm(offsets[-1] - offsets[0]):.1f} km", fontsize=8)
    for number_of_sigmas, linestyle, ellipse in nominal_ellipses:
        ax_inset.plot((ellipse[0] - jpl_b_t) / 1e3, (ellipse[1] - jpl_b_r) / 1e3, color="black", linestyle=linestyle,
                      linewidth=0.7)
    ax_inset.set_xlabel(f"$\\Delta {coordinate_symbols[0]}$ [km]", fontsize=7)
    ax_inset.set_ylabel(f"$\\Delta {coordinate_symbols[1]}$ [km]", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.grid(True, alpha=0.3)

plt.tight_layout()



"""
### B-plane in Öpik coordinates
Same plot as above, with the $(\\xi, \\zeta)$ coordinates computed with `compute_opik_coordinates`: the JPL trace from
the Horizons state, and each saved LOV trace in its own Öpik frame, coloured by $\\sigma_{LOV}$. The circles (Earth,
capture cross section and SBDB-only trace) do not depend on the orientation of the axes. The inset shows the LOV traces
relative to the JPL trace, in kilometres.
"""


fig, axes = plt.subplots(1, len(close_approaches), figsize=(6.5 * len(close_approaches), 7.5), squeeze=False)
for ax, close_approach in zip(axes[0], close_approaches):
    traces = close_approach["lov"]
    jpl_opik = close_approach["jpl_opik"]
    opik_coordinates = np.array([trace["opik_coordinates"] for trace in traces])
    sigmas = np.array([trace["sigma_lov"] for trace in traces])
    nominal = int(np.argmin(np.abs(sigmas)))
    capture_radius = close_encounters.compute_capture_radius(
        earth_radius, earth_gravitational_parameter, traces[nominal]["v_inf"]
    )

    earth_x, earth_y = circle_points(earth_radius)
    ax.fill(earth_x / 1e6, earth_y / 1e6, color="tab:blue", alpha=0.6, label=target_body)
    ax.plot(*(coordinate / 1e6 for coordinate in circle_points(capture_radius)),
            color="tab:blue", linewidth=0.8, label="Capture cross section")
    ax.plot(*(coordinate / 1e6 for coordinate in circle_points(close_approach["sbdb_B"])),
            color="tab:green", linestyle="--", label="SBDB-only trace ($B$ from distance and $v_\\infty$)")
    ax.scatter(jpl_opik[0] / 1e6, jpl_opik[1] / 1e6, facecolors="none", edgecolors="black", marker="o", s=160,
               zorder=3, label="JPL trace (Horizons state)")
    ax.plot(opik_coordinates[:, 0] / 1e6, opik_coordinates[:, 1] / 1e6, color="grey", linewidth=0.8, zorder=3)
    scatter = ax.scatter(opik_coordinates[:, 0] / 1e6, opik_coordinates[:, 1] / 1e6, c=sigmas, cmap=colormap,
                         norm=color_norm, s=25, zorder=4, label="LOV traces ($\\xi$, $\\zeta$)")
    ax.scatter(opik_coordinates[nominal, 0] / 1e6, opik_coordinates[nominal, 1] / 1e6, color="black", marker="*",
               s=120, zorder=5, label="Nominal solution")
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.axvline(0.0, color="grey", linewidth=0.5)
    ax.set_aspect("equal")
    plot_limit = 1.3 * max(max(trace["B"] for trace in traces), close_approach["sbdb_B"]) / 1e6
    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_xlabel("$\\xi$ [$10^3$ km]")
    ax.set_ylabel("$\\zeta$ [$10^3$ km]")
    ax.set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}\n"
                 f"Öpik coordinates (compute_opik_coordinates), {len(traces)} LOV solutions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    fig.colorbar(scatter, ax=ax, shrink=0.6, label="$\\sigma_{LOV}$")

    # Inset: LOV traces relative to the JPL trace, in km, in a square window containing them and the JPL trace
    offsets = (opik_coordinates - jpl_opik) / 1e3
    framed_points = np.vstack([offsets, np.zeros((1, 2))])
    inset_center = 0.5 * (framed_points.min(axis=0) + framed_points.max(axis=0))
    inset_half_width = 0.6 * max(np.ptp(framed_points, axis=0).max(), 0.1)
    jpl_angle = np.arctan2(jpl_opik[1], jpl_opik[0])
    arc_half_angle = 2.0 * (inset_half_width + np.linalg.norm(inset_center)) * 1e3 / close_approach["sbdb_B"]
    arc_angles = np.linspace(jpl_angle - arc_half_angle, jpl_angle + arc_half_angle, 401)
    ax_inset = ax.inset_axes([0.56 if jpl_opik[0] < 0.0 else 0.06, 0.56 if jpl_opik[1] < 0.0 else 0.06, 0.4, 0.4])
    ax_inset.plot((close_approach["sbdb_B"] * np.cos(arc_angles) - jpl_opik[0]) / 1e3,
                  (close_approach["sbdb_B"] * np.sin(arc_angles) - jpl_opik[1]) / 1e3,
                  color="tab:green", linestyle="--")
    ax_inset.scatter(0.0, 0.0, facecolors="none", edgecolors="black", marker="o", s=100, zorder=3)
    ax_inset.plot(offsets[:, 0], offsets[:, 1], color="grey", linewidth=0.8, zorder=3)
    ax_inset.scatter(offsets[:, 0], offsets[:, 1], c=sigmas, cmap=colormap, norm=color_norm, s=15, zorder=4)
    ax_inset.scatter(*offsets[nominal], color="black", marker="*", s=60, zorder=5)
    ax_inset.set_aspect("equal")
    ax_inset.set_xlim(inset_center[0] - inset_half_width, inset_center[0] + inset_half_width)
    ax_inset.set_ylim(inset_center[1] - inset_half_width, inset_center[1] + inset_half_width)
    ax_inset.set_title(f"LOV $-$ JPL: nominal {np.linalg.norm(offsets[nominal]):.1f} km, "
                       f"spread {np.linalg.norm(offsets[-1] - offsets[0]):.1f} km", fontsize=8)
    ax_inset.set_xlabel("$\\Delta \\xi$ [km]", fontsize=7)
    ax_inset.set_ylabel("$\\Delta \\zeta$ [km]", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.grid(True, alpha=0.3)

plt.tight_layout()


fig, axes = plt.subplots(3, len(close_approaches), figsize=(6.5 * len(close_approaches), 9.0), squeeze=False,
                         sharex=True)
for column, close_approach in enumerate(close_approaches):
    traces = close_approach["lov"]
    coordinates = np.array([trace["coordinates_in_jpl_frame"] for trace in traces])
    sigmas = np.array([trace["sigma_lov"] for trace in traces])
    offsets = (coordinates - close_approach["jpl_coordinates"]) / 1e3

    for index, symbol in enumerate(coordinate_symbols):
        axes[0, column].plot(sigmas, offsets[:, index], "o-", markersize=3, label=f"$\\Delta {symbol}$")
    axes[0, column].set_ylabel("LOV $-$ JPL trace [km]")
    axes[0, column].set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}")
    axes[0, column].legend()

    axes[1, column].plot(sigmas, [trace["epoch"] - close_approach["sbdb_epoch"] for trace in traces], "o-",
                         markersize=3, color="tab:purple")
    axes[1, column].set_ylabel("$t_{CA} - t_{CA, JPL}$ [s]")

    # Distance of each trace from the straight line fitted through all of them (principal direction of the traces)
    centered = coordinates - coordinates.mean(axis=0)
    line_direction = np.linalg.svd(centered, full_matrices=False)[2][0]
    distance_from_line = (centered[:, 0] * line_direction[1] - centered[:, 1] * line_direction[0]) / 1e3
    axes[2, column].plot(sigmas, distance_from_line, "o-", markersize=3, color="tab:red")
    axes[2, column].set_ylabel("Distance from fitted line [km]")
    axes[2, column].set_xlabel("$\\sigma_{LOV}$")
    for ax in axes[:, column]:
        ax.grid(alpha=0.3)
        ax.axhline(0.0, color="black", linewidth=0.6)

plt.tight_layout()


"""
### Refined LOV close to the Earth
Only with refined_sigma_interval: the B-plane around the Earth, at the scale of its capture cross section, with the
refined (interpolated) LOV solutions coloured by sigma_LOV and the saved ones that fall in the window, and B as a
function of sigma_LOV for the refined solutions, against the capture radius.
"""

if refined_lov_solutions:
    fig, axes = plt.subplots(2, len(close_approaches), figsize=(6.5 * len(close_approaches), 11.0), squeeze=False)
    for column, close_approach in enumerate(close_approaches):
        refined = close_approach["refined_lov"]
        refined_coordinates = np.array([trace["coordinates_in_jpl_frame"] for trace in refined]) / 1e3
        refined_sigmas_ca = np.array([trace["sigma_lov"] for trace in refined])
        refined_b = np.array([trace["B"] for trace in refined]) / 1e3
        refined_capture_radii = np.array([
            close_encounters.compute_capture_radius(earth_radius, earth_gravitational_parameter, trace["v_inf"])
            for trace in refined
        ]) / 1e3

        # B-plane window centred on the Earth, a few capture radii wide (or wide enough for the closest refined point)
        ax = axes[0, column]
        half_width = max(4.0 * refined_capture_radii.max(), 1.5 * refined_b.min())
        refined_norm = plt.Normalize(vmin=refined_sigmas_ca.min(), vmax=refined_sigmas_ca.max())
        earth_x, earth_y = circle_points(earth_radius)
        ax.fill(earth_x / 1e3, earth_y / 1e3, color="tab:blue", alpha=0.6, label=target_body)
        ax.plot(*(coordinate / 1e3 for coordinate in circle_points(refined_capture_radii.mean() * 1e3)),
                color="tab:blue", linewidth=0.8, label="Capture cross section")
        ax.plot(refined_coordinates[:, 0], refined_coordinates[:, 1], color="grey", linewidth=0.6, zorder=3)
        scatter = ax.scatter(refined_coordinates[:, 0], refined_coordinates[:, 1], c=refined_sigmas_ca,
                             cmap="viridis", norm=refined_norm, s=12, zorder=4, label="Refined LOV traces")
        saved = np.array([trace["coordinates_in_jpl_frame"] for trace in close_approach["lov"]]) / 1e3
        in_window = np.all(np.abs(saved) < half_width, axis=1)
        if in_window.any():
            ax.scatter(saved[in_window, 0], saved[in_window, 1], color="black", marker="s", s=25, zorder=5,
                       label="Saved LOV traces")
        if close_approach["nominal_covariance"] is not None:
            nominal_coordinates = min(close_approach["lov"], key=lambda trace: abs(trace["sigma_lov"]))[
                "coordinates_in_jpl_frame"]
            for number_of_sigmas, linestyle in ((1.0, "-"), (3.0, "--")):
                ellipse = ellipse_points(close_approach["nominal_covariance"], nominal_coordinates, number_of_sigmas,
                                         number_of_points=200001) / 1e3
                ax.plot(ellipse[0], ellipse[1], color="black", linestyle=linestyle, linewidth=0.8,
                        label=f"{number_of_sigmas:.0f}$\\sigma$ ellipse of the nominal solution")
        ax.set_aspect("equal")
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_width, half_width)
        ax.set_xlabel(f"${coordinate_symbols[0]}$ [km]")
        ax.set_ylabel(f"${coordinate_symbols[1]}$ [km]")
        ax.set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}\nRefined LOV close to the Earth")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.colorbar(scatter, ax=ax, shrink=0.7, label="$\\sigma_{LOV}$")

        # B against sigma_LOV: the solutions with B below the capture radius impact the Earth
        ax = axes[1, column]
        ax.plot(refined_sigmas_ca, refined_b, "o-", markersize=2, label="$B$ of the refined LOV solutions")
        ax.plot(refined_sigmas_ca, refined_capture_radii, "k--", linewidth=0.8, label="Capture radius $b_\\oplus$")
        ax.plot(refined_sigmas_ca, np.full_like(refined_sigmas_ca, earth_radius / 1e3), "k:", linewidth=0.8,
                label="Earth radius")
        ax.set_yscale("log")
        ax.set_xlabel("$\\sigma_{LOV}$")
        ax.set_ylabel("$B$ [km]")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    plt.tight_layout()

plt.show()
