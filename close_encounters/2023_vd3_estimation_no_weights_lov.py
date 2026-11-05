import json
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages

from tudatpy import constants
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
from tudatpy.astro import element_conversion, time_representation
from tudatpy.data_input.environment_data import spice
from tudatpy.data_input.environment_data.horizons import HorizonsQuery
from tudatpy.data_input.environment_data.sbdb import SBDBquery
from tudatpy.data_input.tracking_data import get_tracking_data_epoch_bounds
from tudatpy.data_input.tracking_data.mpc import BatchMPC
from tudatpy.data_input.tracking_data.optical_utilities import optical_table_to_tracking_data, read_astropy_optical_data
from tudatpy.dynamics import (
    environment_setup, parameters, parameters_setup, propagation_setup, simulator,
)
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observations_setup import observations_simulation_settings
from tudatpy.math import interpolators
from tudatpy.data_input.resource_paths import get_spice_kernel_path
from tudatpy.data_input.tracking_data.ades.reader import read_ades_data
from tudatpy.data_input.tracking_data.ades import parse_ades_file


# Name of Asteroid whose orbit is to be estimated
TARGET = "2023 VD3"
HORIZONS_TARGET = f"{TARGET};"
DATASET_LABEL = "MPC astrometry"
ADES_OBSERVATIONS_PATH = "2023VD3.obs_xml" # ADES astrometry, whose subFmt field records the format each observation was submitted in
CLOSE_APPROACH_UTC = pd.Timestamp("2023-11-08T17:43:00") # Earth close approach, marked in the residual figures
CLOSE_APPROACH_UTC = pd.Timestamp("2034-11-09T17:55:00")
# We reject these 6 observations due to high residuals (They are recovered when including time uncertainties)
# JPL discards them, so we do too.
LIST_OBS_CODES_TO_EXCLUDE = ["C40"]

# Light-time geometry uses barycentric positions at emission and reception.
GLOBAL_FRAME_ORIGIN = "SSB"
PROPAGATION_CENTRAL_BODY = "Sun"
HORIZONS_ORIGIN = "500@10"
FRAME_ORIENTATION = "J2000"

REFERENCE_EPHEMERIS_STEP = "1h" # step in querying ephemeris from Horizons
PROPAGATION_BUFFER = 2.0 * 31.0 * constants.JULIAN_DAY # buffer of the environment (ephemerides) around the epochs used
# The estimation only propagates over the observation arc, extended by this buffer at both ends (larger than
# ORBIT_COMPARISON_MARGIN). The orbit at the JPL solution epoch is obtained from a separate propagation.
ESTIMATION_PROPAGATION_BUFFER = 10.0 * constants.JULIAN_DAY
PERTURBER_EPHEMERIS_STEP = 14.0 * constants.JULIAN_DAY # step for interpolation of spice perturbers
PERTURBER_EPHEMERIS_BUFFER = constants.JULIAN_YEAR # buffer for interpolation of spice perturbers
PERTURBER_EPHEMERIS_INTERPOLATION_POINTS = 10 # number of points for interpolation of spice perturbers
# A variable step changes the integration nodes at every iteration, which makes the fit jitter without converging
INTEGRATOR_STEP = 1800.0 # [s] Integrator settings
EXPORT_PROPAGATION_MARGIN = 10.0 * INTEGRATOR_STEP # [s] propagation beyond an output epoch, for the interpolation
NUMBER_OF_ESTIMATION_ITERATIONS = 20 # Estimation settings
MINIMUM_RMS_RESIDUAL_CHANGE = 1.0e-12 # [rad] Estimation settings, stops the fit once it has converged
# ADES precTime is in millionths of a day, so 80-column submissions have 1 (6 decimals of a day) or 10 (5 decimals)
ADES_TIME_PRECISION_UNIT = 1.0e-6 * constants.JULIAN_DAY # [s]
TRACKLET_MAXIMUM_GAP = 6.0 * 3600.0 # [s] largest gap between observations of one station used to compute its proper motion

PLOT_PATH = Path(__file__).with_suffix(".pdf")
ARCSEC_PER_RADIAN = 180.0 / np.pi * 3600.0 # unit conversions
MAS_PER_RADIAN = ARCSEC_PER_RADIAN * 1000.0 # unit conversions
ORBIT_COMPARISON_EPOCHS = 300 # number of epochs at which to compare orbits
ORBIT_COMPARISON_MARGIN = 5.0 * constants.JULIAN_DAY

# Estimated orbit at the epoch of the JPL orbit solution, read by target_plane.py for the close approach analysis
ORBIT_SOLUTION_PATH = Path(__file__).with_name(f"tudat_orbit_solution_{TARGET}.json")
ELEMENT_NAMES = ("a", "e", "i", "w", "om", "ma")

# Line of variations (LOV): LOV_STEPS_PER_SIDE solutions on each side of the nominal, LOV_STEP_SIZE_IN_SIGMA standard
# deviations apart, so that 2 * LOV_STEPS_PER_SIDE + 1 solutions (nominal included) cover +-LOV_STEPS_PER_SIDE *
# LOV_STEP_SIZE_IN_SIGMA sigma. The LOV is sampled for the datasets in LOV_DATASETS ("OBS80" and/or "ADES").
LOV_DATASETS = ("OBS80",)
LOV_STEPS_PER_SIDE = 10
LOV_STEP_SIZE_IN_SIGMA = 0.3
LOV_MAXIMUM_ITERATIONS = 5 # iterations of each constrained differential correction
# Scaling of the state used to define the weak direction: positions in au, velocities in au/day
LOV_LENGTH_SCALE = constants.ASTRONOMICAL_UNIT # [m]
LOV_TIME_SCALE = constants.JULIAN_DAY # [s]
# One folder per dataset (the dataset name is appended), with one JSON file per LOV solution, read by the target plane script
LOV_SOLUTIONS_FOLDER = Path(__file__).with_name(f"tudat_lov_solutions_{TARGET}")

# The 16 SB441-N16 perturbers used by JPL for asteroid orbit determination. Their ephemerides and
# gravitational parameters are read from the SB441-N16 and gm_de440 kernels (see SB441_N16_KERNELS).
ASTEROID_PERTURBERS = [
    (1, "Ceres"),
    (2, "Pallas"),
    (3, "Juno"),
    (4, "Vesta"),
    (7, "Iris"),
    (10, "Hygiea"),
    (15, "Eunomia"),
    (16, "Psyche"),
    (31, "Euphrosyne"),
    (52, "Europa"),
    (65, "Cybele"),
    (87, "Sylvia"),
    (88, "Thisbe"),
    (107, "Camilla"),
    (511, "Davida"),
    (704, "Interamnia"),
]
# Loaded after the standard kernels, so that they take precedence. Download them from
# https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/ and
# https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/ into the tudat SPICE kernel folder.
SB441_N16_KERNELS = ("sb441-n16.bsp", "gm_de440.tpc")

#####################################################################
#################   RETRIEVE/PROCESS DATA    ########################
#####################################################################


def load_mpc_astrometry():
    """Load the MPC astrometry and its TDB interval."""
    batch = BatchMPC()
    batch.get_observations([TARGET], use_mpc80_format=True)
    batch.filter(observatories_exclude=LIST_OBS_CODES_TO_EXCLUDE)

    print(f"Loaded {len(batch.table)} MPC optical observations.", flush=True)
    tracking_data, _ = optical_table_to_tracking_data(
        batch.table,
        add_weights=True, # Veres weights
        add_star_catalog_corrections=True, # Correct for catalog biases
    )
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
    return tracking_data, float(first_epoch), float(last_epoch)


def load_mpc_ades_astrometry():
    tracking_data, _ = read_ades_data(
        file_path = ADES_OBSERVATIONS_PATH,
        add_weights = True,
        add_star_catalog_corrections=True)
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
    return tracking_data, float(first_epoch), float(last_epoch)

#####################################################################
#################   CREATE ENVIRONMENT   ############################
#####################################################################
def perturber_ephemeris_settings(number, first_epoch, final_epoch):
    """Tabulate a perturber from SPICE."""

    start = float(first_epoch) - PERTURBER_EPHEMERIS_BUFFER
    end = float(final_epoch) + PERTURBER_EPHEMERIS_BUFFER
    interpolation = interpolators.lagrange_interpolation(PERTURBER_EPHEMERIS_INTERPOLATION_POINTS)
    return environment_setup.ephemeris.interpolated_spice(
        start, end, PERTURBER_EPHEMERIS_STEP, GLOBAL_FRAME_ORIGIN, FRAME_ORIENTATION,
        interpolation, spice.asteroid_spice_id(number))

def load_horizons_reference_state_history(first_epoch, final_epoch):
    """Read the target's Horizons reference trajectory."""
    states = HorizonsQuery(
        query_id=HORIZONS_TARGET, location=HORIZONS_ORIGIN,
        epoch_start=float(first_epoch), epoch_end=float(final_epoch),
        epoch_step=REFERENCE_EPHEMERIS_STEP, extended_query=True,
    ).cartesian(frame_orientation=FRAME_ORIENTATION)
    return dict(zip(states[:, 0], states[:, 1:]))

def create_bodies(first_epoch, final_epoch):
    """Create the estimation environment and Earth observing stations."""
    body_names = [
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
    body_settings = environment_setup.get_default_body_settings(
        body_names,
        GLOBAL_FRAME_ORIGIN,
        FRAME_ORIENTATION,
    )

    for body_name in ["Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]:
        barycenter_name = f"{body_name} Barycenter"
        settings = body_settings.get(body_name)
        settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
            GLOBAL_FRAME_ORIGIN,
            FRAME_ORIENTATION,
            barycenter_name,
        )
        settings.gravity_field_settings = (
            environment_setup.gravity_field.central_spice(barycenter_name)
        )

    earth_settings = body_settings.get("Earth")
    # Convert the Earth gravity model's TT-compatible GM to TDB (IERS §1.2).
    l_b, l_g = 1.550519768e-8, 6.969290134e-10
    earth_settings.gravity_field_settings.gravitational_parameter *= (1.0 - l_b) / (1.0 - l_g)
    earth_settings.shape_settings = environment_setup.shape.oblate_spherical(
        6378137.0,
        1.0 / 298.257223563,
        )
    earth_settings.rotation_model_settings = (
        environment_setup.rotation_model.gcrs_to_itrs(
            environment_setup.rotation_model.iau_2006,
            FRAME_ORIENTATION,
        )
    )
    earth_settings.gravity_field_settings.associated_reference_frame = "ITRS"
    earth_settings.ground_station_settings = (
        environment_setup.ground_station.optical_telescope_stations()
    )

    body_settings.add_empty_settings(TARGET)
    body_settings.get(TARGET).ephemeris_settings = environment_setup.ephemeris.tabulated(
        load_horizons_reference_state_history(first_epoch, final_epoch),
        PROPAGATION_CENTRAL_BODY, FRAME_ORIENTATION )
    for number, _ in ASTEROID_PERTURBERS:
        body_name = str(number)
        spice_id = spice.asteroid_spice_id(number)
        body_settings.add_empty_settings(body_name)
        settings = body_settings.get(body_name)
        settings.ephemeris_settings = perturber_ephemeris_settings(
            number, first_epoch, final_epoch,
        )
        if spice.check_body_property_in_kernel_pool(spice_id, "GM"):
            settings.gravity_field_settings = environment_setup.gravity_field.central_spice(spice_id)
        else:
            raise RuntimeError(
                "Mass not known from spice for body ." + body_name
            )

    return environment_setup.create_system_of_bodies(body_settings)


#####################################################################
#################   ESTIMATION MODEL SETTINGS  ######################
#####################################################################
def acceleration_settings():
    """Return the force model used for the target."""
    target_accelerations = {
        "Sun": [
            propagation_setup.acceleration.point_mass_gravity(),
            propagation_setup.acceleration.relativistic_correction(
                use_schwarzschild=True
            ),
        ],
        "Mercury": [propagation_setup.acceleration.point_mass_gravity()],
        "Venus": [propagation_setup.acceleration.point_mass_gravity()],
        "Earth": [propagation_setup.acceleration.point_mass_gravity()],
        "Moon": [propagation_setup.acceleration.point_mass_gravity()],
        "Mars": [propagation_setup.acceleration.point_mass_gravity()],
        "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
        "Saturn": [propagation_setup.acceleration.point_mass_gravity()],
        "Uranus": [propagation_setup.acceleration.point_mass_gravity()],
        "Neptune": [propagation_setup.acceleration.point_mass_gravity()],
    }
    target_accelerations.update({
        str(number): [
            propagation_setup.acceleration.point_mass_gravity()
        ]
        for number, _ in ASTEROID_PERTURBERS
    })
    return {TARGET: target_accelerations}


def observation_model_settings(observation_dataset):
    """Create an angular position model for every link present in the dataset."""
    corrections = [
        observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(
            ["Sun"]
        )
    ]
    link_ids = dict.fromkeys(
        metadata.link_definition_id for metadata in observation_dataset.observation_set_metadata
    )
    return [
        observable_models_setup.model_settings.angular_position(
            observation_dataset.link_definition(link_id),
            corrections,
        )
        for link_id in link_ids
    ]

#####################################################################
#################   CORE ESTIMATION FUNCTION   ######################
#####################################################################

def translational_propagator_settings(bodies, initial_state, initial_epoch, first_epoch, final_epoch):
    """Propagator settings of the target with the dynamical model of the estimation, from initial_epoch to both ends."""
    acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        acceleration_settings(),
        [TARGET],
        [PROPAGATION_CENTRAL_BODY],
    )
    integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
        time_step=time_representation.Time(INTEGRATOR_STEP),
        coefficient_set=propagation_setup.integrator.CoefficientSets.rkf_78,
    )
    termination_settings = propagation_setup.propagator.non_sequential_termination(
        propagation_setup.propagator.time_termination(final_epoch),
        propagation_setup.propagator.time_termination(first_epoch),
    )
    return propagation_setup.propagator.translational(
        central_bodies=[PROPAGATION_CENTRAL_BODY],
        acceleration_models=acceleration_models,
        bodies_to_integrate=[TARGET],
        initial_states=initial_state,
        initial_time=initial_epoch,
        integrator_settings=integrator_settings,
        termination_settings=termination_settings,
    )


def propagate_to_epoch(bodies, initial_state, initial_epoch, epoch, initial_covariance=None):
    """Heliocentric J2000 state at epoch, propagated from the initial state with the dynamical model of the estimation.

    The propagation only covers initial_epoch to epoch. If initial_covariance is given, the variational equations are
    also integrated, and the covariance propagated to epoch is returned too.
    """
    propagator_settings = translational_propagator_settings(
        bodies, initial_state, initial_epoch,
        min(initial_epoch, epoch) - EXPORT_PROPAGATION_MARGIN, max(initial_epoch, epoch) + EXPORT_PROPAGATION_MARGIN)
    if initial_covariance is None:
        state_history = simulator.create_dynamics_simulator(
            bodies, propagator_settings).propagation_results.state_history_float
    else:
        parameter_set = parameters_setup.create_parameter_set(
            parameters_setup.initial_states(propagator_settings, bodies), bodies, propagator_settings)
        variational_solver = simulator.create_variational_equations_solver(
            bodies, propagator_settings, parameter_set)
        state_history = variational_solver.state_history
    state_interpolator = interpolators.create_one_dimensional_vector_interpolator(
        state_history, interpolators.lagrange_interpolation(8)
    )
    state = np.asarray(state_interpolator.interpolate(float(epoch)))
    if initial_covariance is None:
        return state
    covariance = np.asarray(estimation_analysis.propagate_covariance(
        initial_covariance, variational_solver.state_transition_interface, [float(epoch)])[float(epoch)])
    return state, covariance


def perform_estimation(
        tracking_data,
        observation_start_epoch,
        observation_end_epoch,
        output_epoch,
):
    """Estimate state of target asteroid.

    The environment covers the observation interval and ``output_epoch``, at which the estimated orbit is needed. The
    propagation of the estimation only covers the observation interval, extended by ESTIMATION_PROPAGATION_BUFFER.
    """

    # Set estimation epoch to mid-epoch of observations
    estimation_epoch = 0.5 * (observation_start_epoch + observation_end_epoch)

    # Interval of the environment, extended at both ends by the configured buffer.
    first_epoch = min(observation_start_epoch, output_epoch) - PROPAGATION_BUFFER
    final_epoch = max(observation_end_epoch, output_epoch) + PROPAGATION_BUFFER

    # Create bodies
    bodies = create_bodies(first_epoch, final_epoch)
    initial_state = bodies.get(TARGET).ephemeris.cartesian_state(float(estimation_epoch))

    ################################################################################
    ######################### SHOULD WE RANDOMIZE IT? HOW? #########################
    ################################################################################
    rng = np.random.default_rng(seed=1)
    initial_position_offset = 1e2*1000
    initial_velocity_offset = 10
    initial_guess = initial_state.copy()
    initial_guess[0:3] += (2 * rng.random(3) - 1) * initial_position_offset
    initial_guess[3:6] += (2 * rng.random(3) - 1) * initial_velocity_offset
    ################################################################################
    ################################################################################

    # The environment covers output_epoch, but the estimation only propagates over the observation arc
    propagator_settings = translational_propagator_settings(
        bodies, initial_guess, estimation_epoch,
        observation_start_epoch - ESTIMATION_PROPAGATION_BUFFER,
        observation_end_epoch + ESTIMATION_PROPAGATION_BUFFER,
    )

    print("Creating and populating observation dataset.", flush=True)
    observation_dataset = observations.create_observation_dataset_from_tracking_data(
        tracking_data, bodies, apply_corrections=True)

    # Use the installed Horizons ephemeris before propagation to compute prefit
    # and possibly reject outliers above a given sigma limit.
    simulators = observations_simulation_settings.create_observation_simulators(
        observation_model_settings(observation_dataset), bodies)
    observations.compute_residuals_and_dependent_variables(observation_dataset, simulators, bodies)
    observation_dataset.reject_observations(
        observations.observation_query.active,
        sigma_limit=3, reason="Horizons prefit residual > 3σ")
    print(
        f"Horizons prefit rejection: {observation_dataset.get_observation_ids(observations.observation_query.rejected)} "
        f"out of {len(observation_dataset.get_observation_ids())} observations (prefit >3σ).", flush=True)
    observation_dataset.remove_rejected_observations()

    print("Initializing the estimator and propagating variational equations.", flush=True)
    parameters_to_estimate = parameters_setup.create_parameter_set(
        parameters_setup.initial_states(propagator_settings, bodies),
        bodies,
        propagator_settings,
    )
    estimator = estimation_analysis.Estimator(
        bodies=bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=observation_model_settings(observation_dataset),
        propagator_settings=propagator_settings,
        integrate_on_creation=True,
    )
    estimation_input = estimation_analysis.EstimationInput(
        observation_dataset=observation_dataset,
        outlier_rejection_settings=estimation_analysis.carpino_outlier_rejection_settings(
            chi2_rejection_threshold=9.0,
            chi2_recovery_threshold=4.0,
            maximum_rejected_fraction=1.0,
            first_iteration_with_rejection=1,
        ),
        convergence_checker=estimation_analysis.estimation_convergence_checker(
            maximum_iterations=NUMBER_OF_ESTIMATION_ITERATIONS,
            minimum_residual_change=MINIMUM_RMS_RESIDUAL_CHANGE,
        ),
    )
    estimation_input.define_estimation_settings(
        reintegrate_variational_equations=False,
        reintegrate_equations_on_first_iteration=False,
        print_output_to_terminal=True,
        save_residuals_and_parameters_per_iteration=True,
        save_state_history_per_iteration=True,
    )

    print("Starting estimation; iteration output follows.", flush=True)
    output = estimator.perform_estimation(estimation_input)
    print(
        f"Using last evaluated iteration {output.residual_history.shape[1] - 1} "
        f"for diagnostics (best: {output.best_iteration}; zero-based indices).",
        flush=True,
    )
    # The parameter set, bodies and propagator settings are also returned, for the sampling of the line of variations
    return output, observation_dataset, estimator, parameters_to_estimate, bodies, propagator_settings


#####################################################################
#################   OUTPUT SUMMARY   ################################
#####################################################################


def epoch_to_year(epochs):
    """Convert TDB seconds since J2000 to the year scale used in the figures."""
    return 2000.0 + np.asarray(epochs, dtype=float) / constants.JULIAN_YEAR


def epoch_to_utc_date(epochs):
    """Convert TDB seconds since J2000 to UTC dates."""
    time_scale_converter = time_representation.default_time_scale_converter()
    utc_seconds = [
        time_scale_converter.convert_time(time_representation.tdb_scale, time_representation.utc_scale, float(epoch))
        for epoch in epochs
    ]
    return pd.Timestamp("2000-01-01T12:00:00") + pd.to_timedelta(utc_seconds, unit="s")


def final_residuals(output, vector_data, scalar_components):
    """Select last-iteration residuals by stable scalar observation IDs."""
    indices = [vector_data.vector_row(observation_id, component)
               for observation_id, component in scalar_components]
    return np.asarray(output.residual_history)[indices, -1]


def residual_table(output, observation_dataset):
    """One row per active scalar observation, in the estimator's ordering."""
    data = observation_dataset.get_data(
        observations.observation_query.active,
        fields=("times", "observation_ids", "set_ids", "metadata", "scalar_components", "weight_diagonal"),
        ordering="estimation",
    )
    event_indices = {observation_id: index for index, observation_id in enumerate(data["observation_ids"])}
    scalar_events = np.array([event_indices[observation_id] for observation_id, _ in data["scalar_components"]], dtype=int)
    set_ids = [data["set_ids"][index] for index in scalar_events]
    stations = {
        set_id: metadata["link_definition"].link_ends[observable_models_setup.links.receiver].reference_point
        for set_id, metadata in data["metadata"].items()
    }
    epochs = np.array([float(epoch) for epoch in data["times"]])[scalar_events]
    table = pd.DataFrame({
        "epoch": epochs,
        "year": epoch_to_year(epochs),
        "date_utc": epoch_to_utc_date(epochs),
        "component": [component for _, component in data["scalar_components"]],
        "station": [stations[set_id] for set_id in set_ids],
        "residual": final_residuals(
            output, observation_dataset.observation_vector_data(include_rejected=True), data["scalar_components"]),
        "weight": np.asarray(data["weight_diagonal"]).reshape(-1),
    })
    table["normalized"] = table["residual"].to_numpy() * np.sqrt(table["weight"].to_numpy())
    return table


def print_residual_summary(residuals):
    """Report the physical residual RMS."""
    values = residuals["residual"].to_numpy() * ARCSEC_PER_RADIAN
    rms = np.sqrt(np.mean(values**2))
    print(f"\n{DATASET_LABEL}: {len(values)} scalar residuals, RMS = {rms:.6g} arcsec")


def last_state_history(output):
    """Return the propagated state history from the last evaluated iteration."""
    return output.simulation_results_per_iteration[-1].dynamics_results.state_history_float


def scatter_by_station(axis, panel, column):
    """Plot the ten busiest stations, drawing the grey remainder first."""
    # Stable ties retain Counter's first-occurrence ordering and station colours.
    counts = panel["station"].value_counts(sort=False).sort_values(ascending=False, kind="stable")
    top_labels = counts.index[:10]
    other = panel.loc[~panel["station"].isin(top_labels)]
    if not other.empty:
        axis.scatter(other["date_utc"], other[column], s=9, alpha=0.55, color="lightgrey", label=f"Other ({len(other)})")
    colors = plt.get_cmap("tab10")
    for index, station in enumerate(top_labels):
        selected = panel.loc[panel["station"] == station]
        axis.scatter(selected["date_utc"], selected[column], s=11, alpha=0.8,
                     color=colors(index), label=f"{station} ({len(selected)})")


def finish_figure(figure, axes, xlabel="Year"):
    """Apply the shared zero lines, grids, bottom-row labels and layout."""
    for axis in np.asarray(axes).flat:
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.grid(alpha=0.3)
    for axis in axes[-1]:
        axis.set_xlabel(xlabel)
    figure.tight_layout()


def plot_residuals(residuals):
    """Plot the right ascension and declination panels from the scalar table."""
    figure, axes = plt.subplots(2, 2, figsize=(11.7, 8.5), sharex=True)
    figure.suptitle(DATASET_LABEL)
    for row, name in enumerate(("Right ascension", "Declination")):
        panel = residuals.loc[residuals["component"] == row]
        panel = panel.assign(display_residual=panel["residual"].to_numpy() * ARCSEC_PER_RADIAN)
        for column, field in enumerate(("display_residual", "normalized")):
            axis = axes[row, column]
            scatter_by_station(axis, panel, field)
            axis.axvline(CLOSE_APPROACH_UTC, color="red", linestyle=":", linewidth=1.5,
                         label=f"Close approach ({CLOSE_APPROACH_UTC:%b %d, %H:%M} UTC)")
            rms = np.sqrt(np.mean(panel[field].to_numpy()**2))
            axis.set_title(f"RMS = {rms:.4g} arcsec" if column == 0 else f"Normalized RMS = {rms:.4g}")
            if column == 0:
                axis.legend(loc="best", fontsize=7)
            axis.set_ylabel(f"{name} residual [arcsec]" if column == 0 else f"{name} residual / 1σ uncertainty")
    for axis in axes[-1]:
        axis.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 12)))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    finish_figure(figure, axes, xlabel=f"Date in {residuals['date_utc'].iloc[0].year} (UTC)")


def orbit_difference_rsw(output, estimator, epochs, horizons_states):
    """Return interpolated R/S/W differences and propagated 1σ values in km."""
    state_interpolator = interpolators.create_one_dimensional_vector_interpolator(
        last_state_history(output),
        interpolators.lagrange_interpolation(
            8, boundary_interpolation=interpolators.throw_exception_at_boundary,
            lagrange_boundary_handling=interpolators.lagrange_no_boundary_interpolation,
        ),
    )
    # Orbit/residuals use the last iteration; retain the returned covariance.
    propagated_covariances = estimation_analysis.propagate_covariance(
        output.covariance, estimator.state_transition_interface, list(epochs),
    )
    differences = np.empty((len(epochs), 3))
    sigmas = np.empty_like(differences)
    for index, (epoch, horizons_state) in enumerate(zip(epochs, horizons_states)):
        rotation = inertial_to_rsw_rotation_matrix(horizons_state)
        differences[index] = rotation @ (
                np.asarray(state_interpolator.interpolate(float(epoch)))[:3] - horizons_state[:3]
        )
        position_covariance = np.asarray(propagated_covariances[epoch])[:3, :3]
        covariance_rsw = rotation @ position_covariance @ rotation.T
        sigmas[index] = np.sqrt(np.clip(np.diag(covariance_rsw), 0.0, None))
    return differences / 1000.0, sigmas / 1000.0


def plot_orbit_difference(years, differences, sigmas):
    """Plot precomputed R/S/W differences and formal normalizations."""
    figure, axes = plt.subplots(3, 2, figsize=(11.7, 10.5), sharex=True)
    for component, name in enumerate("RSW"):
        difference = differences[:, component]
        sigma = sigmas[:, component]
        normalized = np.divide(difference, sigma, out=np.full_like(difference, np.nan), where=sigma > 0.0)
        axes[component, 0].plot(years, difference, color="tab:blue")
        axes[component, 1].plot(years, normalized, color="tab:orange")
        axes[component, 0].set_ylabel(f"{name} [km]")
        axes[component, 1].set_ylabel(f"{name} / σ{name}")
    axes[0, 0].set_title("Estimate − Horizons")
    axes[0, 1].set_title("Orbit difference / formal uncertainty")
    figure.suptitle(f"{DATASET_LABEL}\n{TARGET} orbit difference with respect to JPL Horizons")
    finish_figure(figure, axes)


def plot_time_steps(output):
    """Plot accepted time-step magnitudes from the last evaluated iteration."""
    epochs = np.sort(np.fromiter(last_state_history(output), float))
    time_steps = np.diff(epochs)
    years = epoch_to_year(0.5 * (epochs[:-1] + epochs[1:]))
    figure, axis = plt.subplots(figsize=(11.7, 5.0))
    axis.plot(years, time_steps / 3600.0, color="tab:blue")
    axis.set(xlabel="Year", ylabel="Time step [h]",
             title=f"{DATASET_LABEL}\nIntegration time steps (last evaluated iteration)")
    axis.grid(alpha=0.3)
    figure.tight_layout()


def orbit_comparison_epochs(output):
    """Sample the integration interval, excluding both buffered edges."""
    history = last_state_history(output)
    return np.linspace(
        min(history) + ORBIT_COMPARISON_MARGIN, max(history) - ORBIT_COMPARISON_MARGIN, ORBIT_COMPARISON_EPOCHS,
    )


def horizons_states_at(epochs):
    """Query the Horizons states used for the orbit comparisons."""
    print(f"Querying Horizons at {len(epochs)} epochs for orbit-difference plots...", flush=True)
    return HorizonsQuery(
        query_id=HORIZONS_TARGET, location=HORIZONS_ORIGIN,
        epoch_list=list(epochs), extended_query=True,
    ).cartesian(frame_orientation=FRAME_ORIENTATION)[:, 1:]


def show_or_save_figures():
    """Write every figure to the same PDF under Agg, or display interactively."""
    if plt.get_backend().lower() == "agg":
        with PdfPages(PLOT_PATH) as pdf:
            for number in plt.get_fignums():
                pdf.savefig(plt.figure(number))
        plt.close("all")
        print(f"Saved diagnostics to {PLOT_PATH}")
    else:
        print("Displaying figures; close the plot windows to finish.", flush=True)
        plt.show()


def plot_results(output, estimator, residuals):
    """Plot the residual table and interpolated orbit comparison."""
    plot_time_steps(output)
    epochs = orbit_comparison_epochs(output)
    horizons_states = horizons_states_at(epochs)
    print("Creating residual and orbit-difference figures...", flush=True)
    plot_residuals(residuals)
    differences, sigmas = orbit_difference_rsw(output, estimator, epochs, horizons_states)
    plot_orbit_difference(epoch_to_year(epochs), differences, sigmas)
    show_or_save_figures()

def load_ades_observation_info(path):
    """Return the station, UTC date, angles [rad], original format and time precision (precTime) of each observation.

    In the subFmt field of the file, M92 is 80-column format, and A17 and A22 are ADES.
    """
    rows = [
        {
            "date_utc": pd.Timestamp(optical.findtext("obsTime")).tz_localize(None),
            "station": optical.findtext("stn"),
            "ra": np.deg2rad(float(optical.findtext("ra"))),
            "dec": np.deg2rad(float(optical.findtext("dec"))),
            "submitted_as_80col": optical.findtext("subFmt") == "M92",
            "time_precision": float(optical.findtext("precTime", default="nan")),
        }
        for optical in ElementTree.parse(path).getroot().iter("optical")
    ]
    return pd.DataFrame(rows).astype({"date_utc": "datetime64[ns]"}).sort_values("date_utc").reset_index(drop=True)


def compute_proper_motion(observation_info):
    """Add the proper motion of each observation in arcsec/s, from the observed angles of the station that made it.

    Observations of one station closer than TRACKLET_MAXIMUM_GAP form a tracklet, so that the rates include the parallax
    of that station. Each tracklet is fitted with a quadratic in time, or a line when it has fewer than four observations.
    """
    table = observation_info.copy()
    seconds = (table["date_utc"] - table["date_utc"].iloc[0]).dt.total_seconds()
    table["ra_rate"], table["dec_rate"] = np.nan, np.nan
    for station, station_seconds in seconds.groupby(table["station"], sort=False):
        tracklets = (station_seconds.diff() > TRACKLET_MAXIMUM_GAP).cumsum()
        for _, tracklet_seconds in station_seconds.groupby(tracklets):
            if len(tracklet_seconds) < 2:
                raise ValueError(f"Station {station} has an isolated observation, whose proper motion cannot be computed.")
            degree = 2 if len(tracklet_seconds) >= 4 else 1
            times = tracklet_seconds.to_numpy() - tracklet_seconds.mean()
            rows = tracklet_seconds.index
            for angle, rate in (("ra", "ra_rate"), ("dec", "dec_rate")):
                polynomial = np.polyfit(times, np.unwrap(table.loc[rows, angle].to_numpy()), degree)
                table.loc[rows, rate] = np.polyval(np.polyder(polynomial), times) * ARCSEC_PER_RADIAN
    table["ra_rate"] *= np.cos(table["dec"])
    table["rate"] = np.hypot(table["ra_rate"], table["dec_rate"])
    return table


def match_mpc_80col_times(stations, ades_utc_seconds):
    """Return the UTC seconds since J2000 that the MPC 80-column file reports for each ADES observation.

    The times are taken as MPC reports them, which is 5 or 6 decimals of a day depending on the observation. Each
    observation is matched to the closest time of its station, and anything that does not match one to one is an error.
    """
    batch = BatchMPC()
    batch.get_observations([TARGET], use_mpc80_format=True)
    batch.filter(observatories_exclude=LIST_OBS_CODES_TO_EXCLUDE)
    mpc_table = batch.table
    matched_rows = []
    for station, ades_seconds in zip(stations, ades_utc_seconds):
        differences = (mpc_table.loc[mpc_table["observatory"] == station, "epoch_seconds_UTC"] - ades_seconds).abs()
        if differences.empty or differences.min() > 1.0:
            raise ValueError(f"The ADES observation of station {station} at {ades_seconds} s has no MPC 80-column time.")
        matched_rows.append(differences.idxmin())
    if len(set(matched_rows)) != len(mpc_table) or len(matched_rows) != len(mpc_table):
        raise ValueError("The ADES and MPC 80-column observations do not match one to one.")
    return mpc_table.loc[matched_rows, "epoch_seconds_UTC"].to_numpy(dtype=float)


def prefit_residual_table(tracking_data, bodies):
    """Return one row per scalar observation, with its residual with respect to the ephemeris currently in the bodies."""
    observation_dataset = observations.create_observation_dataset_from_tracking_data(
        tracking_data, bodies, apply_corrections=True)
    simulators = observations_simulation_settings.create_observation_simulators(
        observation_model_settings(observation_dataset), bodies)
    observations.compute_residuals_and_dependent_variables(observation_dataset, simulators, bodies)
    data = observation_dataset.get_data(
        observations.observation_query.active,
        fields=("times", "observation_ids", "set_ids", "metadata", "residuals"),
        ordering="estimation",
    )
    stations = {
        set_id: metadata["link_definition"].link_ends[observable_models_setup.links.receiver].reference_point
        for set_id, metadata in data["metadata"].items()
    }
    epochs = np.array([float(epoch) for epoch in data["times"]])
    residuals = np.asarray(data["residuals"], dtype=float).reshape(-1, 2)
    return pd.DataFrame({
        "date_utc": np.repeat(epoch_to_utc_date(epochs), 2),
        "station": np.repeat([stations[set_id] for set_id in data["set_ids"]], 2),
        "component": np.tile((0, 1), len(epochs)),
        "residual": residuals.reshape(-1),
    })


def compute_prefit_time_difference_residuals():
    """Compute prefit residuals of the ADES data on one Horizons trajectory, with its own and with the MPC 80-column times.

    Both cases have the same angles, station models and corrections, and the trajectory is fixed, so that their
    difference only contains the effect of the time reported in each format.
    """
    exact_table = parse_ades_file(ADES_OBSERVATIONS_PATH)
    mpc_time_table = exact_table.copy()
    mpc_time_table["epoch_seconds_UTC"] = match_mpc_80col_times(
        [str(station) for station in exact_table["observatory"]], np.asarray(exact_table["epoch_seconds_UTC"], dtype=float))
    exact_tracking_data, _ = read_astropy_optical_data(
        exact_table, in_degrees=False, add_weights=True, add_star_catalog_corrections=True)
    mpc_time_tracking_data, _ = read_astropy_optical_data(
        mpc_time_table, in_degrees=False, add_weights=True, add_star_catalog_corrections=True)
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(exact_tracking_data)
    bodies = create_bodies(float(first_epoch) - PROPAGATION_BUFFER, float(last_epoch) + PROPAGATION_BUFFER)
    return prefit_residual_table(mpc_time_tracking_data, bodies), prefit_residual_table(exact_tracking_data, bodies)


def plot_residuals_difference_ades_non_ades(
        residuals_80col, residuals_ades,
        title=f"{DATASET_LABEL}: residuals from 80-column and ADES fits", labels=("80-column", "ADES"),
):
    """Plot two sets of residuals of the same observations together, their difference, and the proper motion.

    Colours show the format in which each observation was submitted. An observation submitted in 80-column format
    has the same rounded time in both files, so only those submitted in ADES can differ through that rounding.
    """
    # The two formats give the same observation slightly different times, so match the nearest one of each station
    columns = ["date_utc", "station", "component", "residual"]
    matched = pd.merge_asof(
        residuals_ades[columns].astype({"date_utc": "datetime64[ns]"}).sort_values("date_utc"),
        residuals_80col[columns].astype({"date_utc": "datetime64[ns]"}).sort_values("date_utc"),
        on="date_utc", by=["station", "component"], direction="nearest",
        tolerance=pd.Timedelta(seconds=1), suffixes=("_ades", "_80col"),
    )
    matched = pd.merge_asof(
        matched, compute_proper_motion(load_ades_observation_info(ADES_OBSERVATIONS_PATH)),
        on="date_utc", by="station", direction="nearest", tolerance=pd.Timedelta(seconds=1),
    )
    if (len(residuals_80col) != len(residuals_ades) or matched["residual_80col"].isna().any()
            or matched["submitted_as_80col"].isna().any()):
        raise ValueError("The 80-column and ADES residuals do not contain the same observations.")
    matched["residual_ades"] *= ARCSEC_PER_RADIAN
    matched["residual_80col"] *= ARCSEC_PER_RADIAN
    matched["difference"] = matched["residual_ades"] - matched["residual_80col"]
    if matched.loc[matched["submitted_as_80col"], "time_precision"].isna().any():
        raise ValueError("An observation submitted in 80-column format has no time precision.")
    # The rate of the residuals: raw RA, not RA * cos(Dec), to match the RA residuals
    matched["ra_residual_rate"] = matched["ra_rate"] / np.cos(matched["dec"])
    # The largest time rounding is half of the last reported digit
    matched["worst_rounding"] = 0.5 * matched["time_precision"] * ADES_TIME_PRECISION_UNIT

    rms = lambda values: np.sqrt(np.mean(np.square(values)))
    origins = ((True, "Submitted as 80-column", "tab:blue"), (False, "Submitted as ADES", "tab:orange"))
    rounding_bars = ((10.0, "5 decimals of a day", "black"), (1.0, "6 decimals of a day", "tab:cyan"))
    figure, axes = plt.subplots(3, 2, figsize=(11.7, 10.5), sharex=True, gridspec_kw={"height_ratios": (3, 1, 1)})
    figure.suptitle(title)
    for column, (name, rate_column, rate_name, residual_rate_column) in enumerate((
            ("Right ascension", "ra_rate", "RA·cos(Dec)", "ra_residual_rate"),
            ("Declination", "dec_rate", "Dec", "dec_rate"))):
        panel = matched.loc[matched["component"] == column]
        residual_axis, difference_axis, rate_axis = axes[:, column]
        difference_titles = []
        for submitted_as_80col, origin, color in origins:
            selected = panel.loc[panel["submitted_as_80col"] == submitted_as_80col]
            residual_axis.scatter(selected["date_utc"], selected["residual_80col"], s=26, color=color, alpha=0.5,
                                  label=f"{origin}: {labels[0]} residual ({len(selected)})")
            residual_axis.scatter(selected["date_utc"], selected["residual_ades"], s=26, facecolors="none",
                                  edgecolors=color, linewidths=1.0, label=f"{origin}: {labels[1]} residual ({len(selected)})")
            difference_axis.scatter(selected["date_utc"], selected["difference"], s=14, color=color, label=origin)
            rate_axis.scatter(selected["date_utc"], selected[rate_column].abs(), s=14, color=color)
            difference_titles.append(f"{rms(selected['difference']):.3g}")
        # Blue dots: the error of the worst possible time rounding, at the proper motion of each observation
        for time_precision, digits, color in rounding_bars:
            selected = panel.loc[panel["submitted_as_80col"] & (panel["time_precision"] == time_precision)]
            difference_axis.errorbar(
                selected["date_utc"], selected["difference"],
                yerr=selected[residual_rate_column].abs() * selected["worst_rounding"],
                fmt="none", ecolor=color, elinewidth=0.9, capsize=2, zorder=1,
                label=f"Worst rounding, {digits} ({len(selected)})",
            )
        difference_axis.legend(loc="upper left", fontsize=6)
        for axis in axes[:, column]:
            axis.axvline(CLOSE_APPROACH_UTC, color="red", linestyle=":", linewidth=1.5,
                         label=f"Close approach ({CLOSE_APPROACH_UTC:%b %d, %H:%M} UTC)")
        residual_axis.set_title(
            f"{name}: RMS = {rms(panel['residual_80col']):.4g} arcsec ({labels[0]}), "
            f"{rms(panel['residual_ades']):.4g} arcsec ({labels[1]})", fontsize=8)
        residual_axis.set_ylabel(f"{name} residual [arcsec]")
        residual_axis.legend(loc="best", fontsize=7)
        difference_axis.set_title(
            f"RMS difference [arcsec]: {difference_titles[0]} (80-column origin), "
            f"{difference_titles[1]} (ADES origin)", fontsize=9)
        difference_axis.set_ylabel(f"{labels[1]} − {labels[0]} [arcsec]", fontsize=8)
        rate_axis.set_yscale("log")
        rate_axis.set_ylabel("|Rate| [arcsec/s]")
        rate_axis.set_title(f"{rate_name} proper motion: {panel[rate_column].abs().min():.3g} to "
                            f"{panel[rate_column].abs().max():.3g} arcsec/s", fontsize=9)
    for axis in axes[-1]:
        axis.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 12)))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    finish_figure(figure, axes, xlabel=f"Date in {matched['date_utc'].iloc[0].year} (UTC)")
    show_or_save_figures()


#####################################################################
#################   ORBIT SOLUTION AT THE JPL EPOCH   ###############
#####################################################################


def jpl_orbit_solution():
    """Read the JPL orbit solution from the SBDB: epoch and heliocentric ecliptic elements, in SI units."""
    orbit = SBDBquery(TARGET, full_precision=True)["orbit"]
    elements = orbit["elements"]
    # The SBDB gives the epoch as Julian day (TDB), the semi-major axis in au, and the angles in deg
    epoch = time_representation.julian_day_to_seconds_since_epoch(float(orbit["epoch"].value))
    keplerian_elements = np.array([
        float(elements["a"].value) * constants.ASTRONOMICAL_UNIT,
        float(elements["e"]),
        np.deg2rad(float(elements["i"].value)),
        np.deg2rad(float(elements["w"].value)),
        np.deg2rad(float(elements["om"].value)),
        np.deg2rad(float(elements["ma"].value)),
    ])
    return {
        "orbit_id": str(orbit["orbit_id"]),
        "epoch": epoch,
        "elements": keplerian_elements,
    }


def heliocentric_ecliptic_elements(heliocentric_state, epoch, sun_gravitational_parameter):
    """Convert a heliocentric J2000 (equatorial) state to the SBDB element set: a, e, i, w, om, M (SI, rad)."""
    rotation = spice.compute_rotation_matrix_between_frames(FRAME_ORIENTATION, "ECLIPJ2000", epoch)
    ecliptic_state = np.concatenate([rotation @ heliocentric_state[:3], rotation @ heliocentric_state[3:]])
    # Tudat ordering: a, e, i, argument of periapsis, longitude of the ascending node, true anomaly
    keplerian_state = element_conversion.cartesian_to_keplerian(ecliptic_state, sun_gravitational_parameter)
    mean_anomaly = element_conversion.true_to_mean_anomaly(keplerian_state[1], keplerian_state[5])
    elements = np.array(keplerian_state)
    elements[3:5] = np.mod(elements[3:5], 2.0 * np.pi)
    elements[5] = np.mod(mean_anomaly, 2.0 * np.pi)
    return elements


def export_orbit_solution(output, estimator, jpl, orbit_solution_path: str, appendix_str: str | None = None,
                          bodies=None, estimation_epoch=None):
    """Retrieve the estimated orbit at the JPL orbit solution epoch, compare it with JPL, and save it."""
    epoch = jpl["epoch"]

    # Heliocentric J2000 state and covariance of the estimated solution at the JPL epoch, which is outside the
    # propagation of the estimation, so they are propagated from the estimation epoch
    heliocentric_state, propagated_covariance = propagate_to_epoch(
        bodies, np.asarray(output.final_parameters, dtype=float)[:6], estimation_epoch, epoch,
        initial_covariance=np.asarray(output.covariance)[:6, :6])
    sun_gravitational_parameter = spice.get_body_gravitational_parameter("Sun")
    elements = heliocentric_ecliptic_elements(heliocentric_state, epoch, sun_gravitational_parameter)

    # Comparison of the osculating elements with the JPL solution
    print(f"\nOrbit solution at the JPL orbit solution epoch "
          f"({time_representation.DateTime.from_epoch(epoch).to_iso_string()[:19]} TDB), {DATASET_LABEL}")
    print(f"  {'':10} {'tudat':>24} {'JPL ' + jpl['orbit_id']:>24} {'tudat - JPL':>16}")
    print(f"  {'a [au]':10} {elements[0] / constants.ASTRONOMICAL_UNIT:24.16f} "
          f"{jpl['elements'][0] / constants.ASTRONOMICAL_UNIT:24.16f} {elements[0] - jpl['elements'][0]:13.3f} m")
    print(f"  {'e [-]':10} {elements[1]:24.16f} {jpl['elements'][1]:24.16f} {elements[1] - jpl['elements'][1]:16.3e}")
    for index, name in zip(range(2, 6), ELEMENT_NAMES[2:]):
        difference = np.angle(np.exp(1j * (elements[index] - jpl["elements"][index]))) * MAS_PER_RADIAN
        print(f"  {name + ' [deg]':10} {np.rad2deg(elements[index]):24.16f} "
              f"{np.rad2deg(jpl['elements'][index]):24.16f} {difference:12.3f} mas")

    # Comparison of the heliocentric state with Horizons, in the radial/along-track/cross-track frame
    horizons_state = horizons_states_at([epoch])[0]
    rotation = inertial_to_rsw_rotation_matrix(horizons_state)
    position_difference = rotation @ (heliocentric_state[:3] - horizons_state[:3])
    velocity_difference = rotation @ (heliocentric_state[3:] - horizons_state[3:])
    position_sigma = np.sqrt(np.clip(np.diag(rotation @ propagated_covariance[:3, :3] @ rotation.T), 0.0, None))
    velocity_sigma = np.sqrt(np.clip(np.diag(rotation @ propagated_covariance[3:6, 3:6] @ rotation.T), 0.0, None))
    print("  Heliocentric state, tudat - Horizons (tudat 1-sigma):")
    for component, name in enumerate(("R", "S", "W")):
        print(f"    {name}: {position_difference[component]:12.3f} m ({position_sigma[component]:.3f} m), "
              f"{velocity_difference[component] * 1e3:10.4f} mm/s ({velocity_sigma[component] * 1e3:.4f} mm/s)")

    solution = {
        "target": TARGET,
        "dataset": DATASET_LABEL,
        "jpl_orbit_id": jpl["orbit_id"],
        "epoch_tdb_seconds_since_j2000": float(epoch),
        "epoch_julian_day_tdb": float(time_representation.seconds_since_epoch_to_julian_day(epoch)),
        "central_body": "Sun",
        "frame_orientation": "ECLIPJ2000",
        "sun_gravitational_parameter": float(sun_gravitational_parameter),
        "elements": {
            "semi_major_axis": float(elements[0]),
            "eccentricity": float(elements[1]),
            "inclination": float(elements[2]),
            "argument_of_periapsis": float(elements[3]),
            "longitude_of_ascending_node": float(elements[4]),
            "mean_anomaly": float(elements[5]),
        },
        "units": "m, rad, m/s^2",
        # Non-gravitational accelerations are not part of the dynamical model; target_plane.py reads these values
        "A1": 0.0,
        "A2": 0.0,
        "heliocentric_state_j2000": [float(value) for value in heliocentric_state],
    }

    ORBIT_SOLUTION_PATH = orbit_solution_path.with_name(
        orbit_solution_path.stem + appendix_str + ".json"
    )
    ORBIT_SOLUTION_PATH.write_text(json.dumps(solution, indent=2))
    print(f"Saved the orbit solution to {ORBIT_SOLUTION_PATH}")


#####################################################################
#################   LINE OF VARIATIONS   ############################
#####################################################################
"""
The line of variations (LOV) is sampled by constrained differential corrections (Milani et al. 2005). Starting from the
nominal solution, each step:

1. computes the weak direction, the eigenvector of the largest eigenvalue of the unconstrained covariance at the current
   point, in the scaled coordinates of LOV_LENGTH_SCALE and LOV_TIME_SCALE (the eigenvectors of a covariance with mixed
   units depend on those units, so the scaling is part of the definition of the LOV);
2. moves the state by LOV_STEP_SIZE_IN_SIGMA times the standard deviation along that direction;
3. corrects the moved state with a differential correction constrained to the hyperplane orthogonal to the weak direction,
   g^T dx = 0, set with set_initial_state_correction_constraint.

The weak direction is computed again at every corrected point, so that the sampling follows the curvature of the LOV.
It is computed from the unconstrained covariance at that point: the covariance of the constrained fit has one direction
frozen, so it does not give the next weak direction. The observations rejected in the nominal estimation stay rejected,
so that all LOV solutions are fitted to the same data.
"""


def lov_scaling_matrix():
    """Diagonal matrix from scaled LOV coordinates to the Cartesian state in SI units."""
    velocity_scale = LOV_LENGTH_SCALE / LOV_TIME_SCALE
    return np.diag([LOV_LENGTH_SCALE] * 3 + [velocity_scale] * 3)


def weak_direction(covariance, previous_direction=None):
    """Return the weak direction in scaled coordinates (unit vector) and its standard deviation (scaled).

    The sign is kept aligned with previous_direction, so that the walk does not reverse from one point to the next.
    """
    inverse_scaling = np.linalg.inv(lov_scaling_matrix())
    scaled_covariance = inverse_scaling @ np.asarray(covariance)[:6, :6] @ inverse_scaling
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (scaled_covariance + scaled_covariance.T))
    direction = eigenvectors[:, -1] / np.linalg.norm(eigenvectors[:, -1])  # eigh sorts the eigenvalues in ascending order
    if previous_direction is not None and np.dot(direction, previous_direction) < 0.0:
        direction = -direction
    return direction, float(np.sqrt(eigenvalues[-1]))


def lov_fit_statistics(output, observation_dataset):
    """Return the RMS residual [arcsec], normalized RMS and chi-square of an estimation output, on the active observations."""
    residuals = residual_table(output, observation_dataset)
    normalized = residuals["normalized"].to_numpy()
    return {
        "rms_arcsec": float(np.sqrt(np.mean((residuals["residual"].to_numpy() * ARCSEC_PER_RADIAN) ** 2))),
        "normalized_rms": float(np.sqrt(np.mean(normalized ** 2))),
        "chi2": float(np.sum(normalized ** 2)),
    }


def unconstrained_covariance(state, estimation):
    """Unconstrained covariance at the given initial state, with the variational equations integrated from that state."""
    parameters.remove_parameter_correction_constraints(estimation["parameters"])
    estimation["parameters"].parameter_vector = state
    covariance_input = estimation_analysis.CovarianceAnalysisInput(estimation["dataset"])
    covariance_input.define_covariance_settings(
        reintegrate_variational_equations=True, print_output_to_terminal=False)
    return np.asarray(estimation["estimator"].compute_covariance(covariance_input).covariance)


def constrained_correction(state_guess, constraint_direction, estimation):
    """Differential correction of state_guess, with its correction orthogonal to constraint_direction (SI units)."""
    estimation["parameters"].parameter_vector = state_guess
    parameters.set_initial_state_correction_constraint(estimation["parameters"], constraint_direction)
    estimation_input = estimation_analysis.EstimationInput(
        observation_dataset=estimation["dataset"],
        convergence_checker=estimation_analysis.estimation_convergence_checker(
            maximum_iterations=LOV_MAXIMUM_ITERATIONS,
            minimum_residual_change=MINIMUM_RMS_RESIDUAL_CHANGE,
        ),
    )
    estimation_input.define_estimation_settings(
        reintegrate_variational_equations=True,
        print_output_to_terminal=False,
        save_residuals_and_parameters_per_iteration=True,
        save_state_history_per_iteration=False,
    )
    try:
        output = estimation["estimator"].perform_estimation(estimation_input)
    finally:
        parameters.remove_parameter_correction_constraints(estimation["parameters"])
    return output


def sample_lov_branch(sign, nominal_point, estimation):
    """Walk from the nominal solution along the LOV, in the direction sign (+1 or -1) of the nominal weak direction."""
    scaling = lov_scaling_matrix()
    inverse_scaling = np.linalg.inv(scaling)
    points = []
    state = nominal_point["state"]
    direction, sigma = nominal_point["weak_direction_scaled"], nominal_point["weak_sigma_scaled"]
    for step in range(1, LOV_STEPS_PER_SIDE + 1):
        # Step of LOV_STEP_SIZE_IN_SIGMA standard deviations along the weak direction, in SI units
        state_guess = state + sign * LOV_STEP_SIZE_IN_SIGMA * sigma * (scaling @ direction)
        # The hyperplane orthogonal to the weak direction in scaled coordinates is (S^-1 v)^T dx = 0 in SI units
        try:
            output = constrained_correction(state_guess, inverse_scaling @ direction, estimation)
        except RuntimeError as error:
            print(f"  LOV step {sign * step:+d}: the constrained correction failed ({error}); this branch stops here.")
            break
        state = np.asarray(output.final_parameters, dtype=float)[:6]
        covariance = unconstrained_covariance(state, estimation)
        direction, sigma = weak_direction(covariance, direction)
        point = {
            "index": sign * step,
            "sigma_lov": sign * step * LOV_STEP_SIZE_IN_SIGMA,
            "state": state,
            "covariance": covariance[:6, :6],
            "weak_direction_scaled": direction,
            "weak_sigma_scaled": sigma,
            **lov_fit_statistics(output, estimation["dataset"]),
        }
        point["delta_chi2"] = point["chi2"] - nominal_point["chi2"]
        print(f"  LOV {point['index']:+3d} (sigma_LOV = {point['sigma_lov']:+.2f}): RMS = {point['rms_arcsec']:.4f} arcsec, "
              f"delta chi2 = {point['delta_chi2']:.4f} (linear: {point['sigma_lov'] ** 2:.4f})", flush=True)
        points.append(point)
    return points


def sample_lov(output, observation_dataset, estimator, parameters_to_estimate):
    """Sample the LOV on both sides of the nominal solution, ordered from the most negative to the most positive index."""
    estimation = {"dataset": observation_dataset, "estimator": estimator, "parameters": parameters_to_estimate}
    nominal_state = np.asarray(output.final_parameters, dtype=float)[:6]
    nominal_covariance = np.asarray(output.covariance)[:6, :6]
    direction, sigma = weak_direction(nominal_covariance)
    nominal_point = {
        "index": 0,
        "sigma_lov": 0.0,
        "state": nominal_state,
        "covariance": nominal_covariance,
        "weak_direction_scaled": direction,
        "weak_sigma_scaled": sigma,
        **lov_fit_statistics(output, observation_dataset),
        "delta_chi2": 0.0,
    }
    print(f"\nSampling the LOV: {LOV_STEPS_PER_SIDE} steps of {LOV_STEP_SIZE_IN_SIGMA} sigma on each side "
          f"(nominal weak direction, scaled: {np.array2string(direction, precision=4)}; "
          f"1-sigma: {sigma * LOV_LENGTH_SCALE / 1000.0:.3f} km).", flush=True)
    negative = sample_lov_branch(-1, nominal_point, estimation)
    positive = sample_lov_branch(+1, nominal_point, estimation)
    # Leave the parameter set at the nominal solution
    parameters_to_estimate.parameter_vector = nominal_state
    return negative[::-1] + [nominal_point] + positive


def export_lov_solutions(lov_points, bodies, propagator_settings, estimation_epoch, jpl, appendix_str):
    """Save each LOV solution at the JPL orbit solution epoch, in the format of export_orbit_solution, plus its LOV data.

    The files are written to one folder per dataset, with a summary listing them in order along the LOV.
    """
    epoch = jpl["epoch"]
    estimation_epoch = float(estimation_epoch)
    sun_gravitational_parameter = spice.get_body_gravitational_parameter("Sun")
    folder = LOV_SOLUTIONS_FOLDER.with_name(LOV_SOLUTIONS_FOLDER.name + appendix_str)
    folder.mkdir(exist_ok=True)
    summary = []
    for point in lov_points:
        heliocentric_state = propagate_to_epoch(bodies, point["state"], estimation_epoch, epoch)
        elements = heliocentric_ecliptic_elements(heliocentric_state, epoch, sun_gravitational_parameter)
        solution = {
            "target": TARGET,
            "dataset": DATASET_LABEL,
            "jpl_orbit_id": jpl["orbit_id"],
            "epoch_tdb_seconds_since_j2000": float(epoch),
            "epoch_julian_day_tdb": float(time_representation.seconds_since_epoch_to_julian_day(epoch)),
            "central_body": "Sun",
            "frame_orientation": "ECLIPJ2000",
            "sun_gravitational_parameter": float(sun_gravitational_parameter),
            "elements": dict(zip(
                ("semi_major_axis", "eccentricity", "inclination", "argument_of_periapsis",
                 "longitude_of_ascending_node", "mean_anomaly"),
                (float(value) for value in elements))),
            "units": "m, rad, m/s^2",
            "A1": 0.0,
            "A2": 0.0,
            "heliocentric_state_j2000": [float(value) for value in heliocentric_state],
            "lov": {
                "index": int(point["index"]),
                "sigma_lov": float(point["sigma_lov"]),
                "step_size_in_sigma": LOV_STEP_SIZE_IN_SIGMA,
                "steps_per_side": LOV_STEPS_PER_SIDE,
                "length_scale_m": LOV_LENGTH_SCALE,
                "time_scale_s": LOV_TIME_SCALE,
                "rms_arcsec": point["rms_arcsec"],
                "normalized_rms": point["normalized_rms"],
                "chi2": point["chi2"],
                "delta_chi2": point["delta_chi2"],
                # Estimated (heliocentric J2000) state, its unconstrained covariance and its weak direction (scaled)
                "estimation_epoch_tdb_seconds_since_j2000": estimation_epoch,
                "state_at_estimation_epoch_j2000": [float(value) for value in point["state"]],
                "covariance_at_estimation_epoch_j2000": np.asarray(point["covariance"]).tolist(),
                "weak_direction_scaled": [float(value) for value in point["weak_direction_scaled"]],
                "weak_sigma_scaled": point["weak_sigma_scaled"],
            },
        }
        path = folder / f"lov_{point['index']:+03d}.json"
        path.write_text(json.dumps(solution, indent=2))
        summary.append({"index": int(point["index"]), "sigma_lov": float(point["sigma_lov"]), "file": path.name,
                        "delta_chi2": point["delta_chi2"]})
    (folder / "lov_summary.json").write_text(json.dumps({"target": TARGET, "dataset": DATASET_LABEL + appendix_str,
                                                         "solutions": summary}, indent=2))
    print(f"Saved {len(lov_points)} LOV solutions to {folder}")


def plot_lov(lov_points, appendix_str):
    """Plot the LOV positions with respect to the nominal at the estimation epoch, and delta chi-square along the LOV."""
    labels = np.array([point["sigma_lov"] for point in lov_points])
    nominal = next(point for point in lov_points if point["index"] == 0)
    positions = np.array([point["state"][:3] - nominal["state"][:3] for point in lov_points]) / 1000.0
    figure = plt.figure(figsize=(11.7, 5.5))
    figure.suptitle(f"{DATASET_LABEL} ({appendix_str}): line of variations of {TARGET}")
    axis = figure.add_subplot(121, projection="3d")
    axis.plot(*positions.T, color="grey", linewidth=1)
    scatter = axis.scatter(*positions.T, c=labels, cmap="coolwarm", s=30)
    axis.scatter(0.0, 0.0, 0.0, color="black", marker="*", s=150, label="Nominal")
    half_range = 1.1 * np.max(np.abs(positions)) if np.any(positions) else 1.0
    for set_limits in (axis.set_xlim, axis.set_ylim, axis.set_zlim):
        set_limits(-half_range, half_range)
    axis.set_box_aspect((1, 1, 1))
    axis.set(xlabel="Δx [km]", ylabel="Δy [km]", zlabel="Δz [km]", title="Position at the estimation epoch (J2000)")
    axis.legend(loc="upper right")
    figure.colorbar(scatter, ax=axis, shrink=0.6, label="σ_LOV")
    axis = figure.add_subplot(122)
    axis.plot(labels, [point["delta_chi2"] for point in lov_points], "o-", label="Δχ² of the LOV solutions")
    axis.plot(labels, labels ** 2, "k--", linewidth=0.8, label="σ_LOV² (linear approximation)")
    axis.set(xlabel="σ_LOV", ylabel="Δχ² with respect to the nominal", title="Fit along the LOV")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()


def main():
    """Estimate the orbit of the target from MPC astrometry and compare it with JPL."""
    print(f"Starting estimation of {TARGET}", flush=True)
    spice.load_standard_kernels()
    for kernel in SB441_N16_KERNELS:
        spice.load_kernel(str(Path(get_spice_kernel_path()) / kernel))
    tracking_data, observation_start_epoch, observation_end_epoch = load_mpc_astrometry()
    tracking_data_ades, observation_start_epoch_ades, observation_end_epoch_ades = load_mpc_ades_astrometry()
    print(observation_start_epoch-observation_start_epoch_ades)
    print(observation_end_epoch-observation_end_epoch_ades)
    # The estimated orbit is exported at the epoch of the JPL orbit solution, which must be covered by the propagation
    jpl_solution = jpl_orbit_solution()
    print(f"\nRunning estimation for: {DATASET_LABEL}...", flush=True)
    output, dataset, estimator, parameters_to_estimate, bodies, propagator_settings = perform_estimation(
        tracking_data, observation_start_epoch, observation_end_epoch, jpl_solution["epoch"],
    )
    (output_ades, dataset_ades, estimator_ades, parameters_to_estimate_ades, bodies_ades,
     propagator_settings_ades) = perform_estimation(
        tracking_data_ades, observation_start_epoch_ades, observation_end_epoch_ades, jpl_solution["epoch"],
    )
    residuals = residual_table(output, dataset)
    residuals_ades = residual_table(output_ades, dataset_ades)
    print_residual_summary(residuals)
    print_residual_summary(residuals_ades)
    export_orbit_solution(output, estimator, jpl_solution, ORBIT_SOLUTION_PATH, appendix_str = "OBS80",
                          bodies=bodies, estimation_epoch=0.5 * (observation_start_epoch + observation_end_epoch))
    export_orbit_solution(output_ades, estimator_ades, jpl_solution, ORBIT_SOLUTION_PATH, appendix_str = "ADES",
                          bodies=bodies_ades,
                          estimation_epoch=0.5 * (observation_start_epoch_ades + observation_end_epoch_ades))

    # Line of variations, sampled after the nominal solutions have been exported
    estimations = {
        "OBS80": (output, dataset, estimator, parameters_to_estimate, bodies, propagator_settings,
                  0.5 * (observation_start_epoch + observation_end_epoch)),
        "ADES": (output_ades, dataset_ades, estimator_ades, parameters_to_estimate_ades, bodies_ades,
                 propagator_settings_ades, 0.5 * (observation_start_epoch_ades + observation_end_epoch_ades)),
    }  # the last entry is the estimation epoch, as set in perform_estimation
    for appendix_str in LOV_DATASETS:
        (lov_output, lov_dataset, lov_estimator, lov_parameters, lov_bodies,
         lov_propagator_settings, lov_estimation_epoch) = estimations[appendix_str]
        print(f"\nLine of variations for: {DATASET_LABEL} ({appendix_str})", flush=True)
        lov_points = sample_lov(lov_output, lov_dataset, lov_estimator, lov_parameters)
        export_lov_solutions(lov_points, lov_bodies, lov_propagator_settings, lov_estimation_epoch, jpl_solution, appendix_str)
        plot_lov(lov_points, appendix_str)
    plot_results(output, estimator, residuals)
    plot_results(output_ades, estimator_ades, residuals_ades)
    plot_residuals_difference_ades_non_ades(residuals, residuals_ades)
    prefit_mpc_time, prefit_ades_time = compute_prefit_time_difference_residuals()
    plot_residuals_difference_ades_non_ades(
        prefit_mpc_time, prefit_ades_time,
        title=f"{DATASET_LABEL}: prefit residuals on the Horizons trajectory, with the same angles",
        labels=("MPC 80-column time", "ADES time"),
    )


if __name__ == "__main__":
    # Keep Python progress visible in terminals, IDE consoles and redirected logs.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    main()
