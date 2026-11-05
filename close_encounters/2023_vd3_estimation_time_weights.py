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
from tudatpy.data_input.tracking_data.optical_utilities import optical_table_to_tracking_data
from tudatpy.dynamics import (
    environment_setup, parameters_setup, propagation_setup,
)
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observations_setup import observations_simulation_settings
from tudatpy.math import interpolators
from tudatpy.data_input.resource_paths import get_spice_kernel_path
from tudatpy.data_input.tracking_data.ades.reader import read_ades_data


# Name of Asteroid whose orbit is to be estimated
TARGET = "2023 VD3"
HORIZONS_TARGET = f"{TARGET};"
DATASET_LABEL = "MPC astrometry" # set in main to the label of the run in progress (see DATASET_LABELS)
# The estimation is run twice, on the same 94 observations with the same Aegis post-fit weights, only changing the
# time tags (and the precision of the angles): once with the MPC 80-column times, rounded to 5 or 6 decimals of a
# day, and once with the ADES times, as in 2023_vd3_estimation_no_time_weights.py
DATASET_LABELS = {
    "OBS80": "MPC astrometry, 80-column times",
    "ADES": "MPC astrometry, ADES times",
}
ADES_OBSERVATIONS_PATH = Path(__file__).with_name("2023VD3.obs_xml") # ADES astrometry, with the original time tags
CLOSE_APPROACH_UTC = pd.Timestamp("2023-11-08T17:43:00") # Earth close approach, marked in the residual figures

# Aegis accepts all 94 observations, including those of C40, which the time uncertainty in its weights deweights.
LIST_OBS_CODES_TO_EXCLUDE = []

# Aegis post-fit astrometry: sigRA_post is on the sky (RA * cos(dec)), and sigRA_post, sigDec_post are in arcsec.
# Both include a time uncertainty projected along the sky motion, and sigCorr_post is the resulting correlation.
POST_FIT_WEIGHTS_PATH = Path(__file__).with_name("2023VD3.rwo_xml")
USE_POST_FIT_CORRELATION = True # False sets the correlation to zero, to isolate its effect
WEIGHT_MATCH_TIME_TOLERANCE = 1.0 # [s] largest time difference between an observation and its Aegis row
WEIGHT_MATCH_ANGLE_TOLERANCE = 0.5 # [arcsec] largest RA * cos(dec) or Dec difference between them
PREFIT_SIGMA_LIMIT = 3.0 # prefit outliers above this limit are reported, not rejected
TRACKLET_MAXIMUM_GAP = 6.0 * 3600.0 # [s] largest gap between observations of one station used to compute its sky rates

# Light-time geometry uses barycentric positions at emission and reception.
GLOBAL_FRAME_ORIGIN = "SSB"
PROPAGATION_CENTRAL_BODY = "Sun"
HORIZONS_ORIGIN = "500@10"
FRAME_ORIENTATION = "J2000"

REFERENCE_EPHEMERIS_STEP = "1h" # step in querying ephemeris from Horizons
PROPAGATION_BUFFER = 2.0 * 31.0 * constants.JULIAN_DAY # buffer for the propagation
PERTURBER_EPHEMERIS_STEP = 14.0 * constants.JULIAN_DAY # step for interpolation of spice perturbers
PERTURBER_EPHEMERIS_BUFFER = constants.JULIAN_YEAR # buffer for interpolation of spice perturbers
PERTURBER_EPHEMERIS_INTERPOLATION_POINTS = 10 # number of points for interpolation of spice perturbers
# A variable step changes the integration nodes at every iteration, which makes the fit jitter without converging
INTEGRATOR_STEP = 1800.0 # [s] Integrator settings
NUMBER_OF_ESTIMATION_ITERATIONS = 20 # Estimation settings
MINIMUM_RMS_RESIDUAL_CHANGE = 1.0e-12 # [rad] Estimation settings, stops the fit once it has converged

PLOT_PATH = Path(__file__).with_suffix(".pdf")
ARCSEC_PER_RADIAN = 180.0 / np.pi * 3600.0 # unit conversions
ORBIT_COMPARISON_EPOCHS = 300 # number of epochs at which the orbit is compared with Horizons
ORBIT_COMPARISON_MARGIN = 5.0 * constants.JULIAN_DAY # excluded at both ends of the propagation in that comparison

# Aegis orbit solution: heliocentric mean ecliptic J2000 elements, whose first record is at the middle of the arc
AEGIS_ORBIT_PATH = Path(__file__).with_name("2023VD3.orb")
GAUSS_GRAVITATIONAL_CONSTANT = 0.01720209895 # [au^(3/2)/day] defines the Aegis elements
AEGIS_ELEMENT_NAMES = ("a [au]", "e sin(LP)", "e cos(LP)", "tan(i/2) sin(LN)", "tan(i/2) cos(LN)", "mean long. [deg]")

# Estimated orbit at the epoch of the Aegis orbit solution; the name of the run (OBS80 or ADES) is appended
ORBIT_SOLUTION_PATH = Path(__file__).with_name(f"tudat_orbit_solution_{TARGET}_time_weights.json")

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
        add_weights=True, # Veres weights, all replaced by the Aegis post-fit weights
        add_star_catalog_corrections=True, # Correct for catalog biases
    )
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
    return tracking_data, float(first_epoch), float(last_epoch)


def load_mpc_ades_astrometry():
    """Load the ADES astrometry and its TDB interval.

    Same observations as load_mpc_astrometry, but with the times (and angles) of the ADES file. The Veres weights and
    star catalog corrections are applied as for the 80-column astrometry; the weights are then replaced by the Aegis
    post-fit weights, matched by station and time (within WEIGHT_MATCH_TIME_TOLERANCE) as for the 80-column data.
    """
    tracking_data, _ = read_ades_data(
        file_path=str(ADES_OBSERVATIONS_PATH),
        add_weights=True, # Veres weights, all replaced by the Aegis post-fit weights
        add_star_catalog_corrections=True, # Correct for catalog biases
    )
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
    return tracking_data, float(first_epoch), float(last_epoch)


def load_post_fit_weights(path):
    """Read the Aegis post-fit astrometric uncertainties and residuals of each observation from an ADES XML file."""
    time_scale_converter = time_representation.default_time_scale_converter()
    rows = []
    for optical in ElementTree.parse(path).getroot().iter("optical"):
        local_use = optical.find("localUse")
        # ADES times are UTC; seconds since J2000 follow the convention of the MPC table
        utc_seconds = (pd.Timestamp(optical.findtext("obsTime")) - pd.Timestamp("2000-01-01T12:00:00Z")).total_seconds()
        rows.append({
            "station": optical.findtext("stn"),
            "selection": optical.findtext("selAst"),
            "tdb_seconds": time_scale_converter.convert_time(
                time_representation.utc_scale, time_representation.tdb_scale, utc_seconds),
            "ra": np.deg2rad(float(optical.findtext("ra"))),
            "dec": np.deg2rad(float(optical.findtext("dec"))),
            "res_ra": float(optical.findtext("resRA")),
            "res_dec": float(optical.findtext("resDec")),
            "sigma_ra": float(local_use.findtext("sigRA_post")),
            "sigma_dec": float(local_use.findtext("sigDec_post")),
            "correlation": float(local_use.findtext("sigCorr_post")),
            "chi": float(local_use.findtext("chi")),
        })
    table = pd.DataFrame(rows)
    if table.empty or not (table["selection"] == "A").all():
        raise ValueError(f"{path} must contain observations that were all accepted by Aegis.")
    if not ((table["sigma_ra"] > 0.0) & (table["sigma_dec"] > 0.0) & (table["correlation"].abs() < 1.0)).all():
        raise ValueError(f"{path} contains invalid uncertainties or correlations.")
    return table


def angular_covariance_block(declination, sigma_ra, sigma_dec, correlation):
    """Return the covariance of (RA, Dec) in rad^2, from on-sky uncertainties in rad and their correlation."""
    cos_dec = np.cos(declination)
    covariance = correlation * sigma_ra * sigma_dec / cos_dec
    return np.array([[sigma_ra**2 / cos_dec**2, covariance], [covariance, sigma_dec**2]])


def angular_weight_block(declination, sigma_ra, sigma_dec, correlation):
    """Return the inverse of the covariance of (RA, Dec) in rad^-2, as an exactly symmetric matrix."""
    cos_dec = np.cos(declination)
    off_diagonal = -correlation * cos_dec / (sigma_ra * sigma_dec)
    return np.array([
        [cos_dec**2 / sigma_ra**2, off_diagonal],
        [off_diagonal, 1.0 / sigma_dec**2],
    ]) / (1.0 - correlation**2)


def observation_stations(observation_dataset):
    """Return the observation ids and epochs of the active observations, and their receiving stations."""
    data = observation_dataset.get_data(
        observations.observation_query.active,
        fields=("times", "observation_ids", "set_ids", "metadata"),
        ordering="estimation",
    )
    stations = {
        set_id: metadata["link_definition"].link_ends[observable_models_setup.links.receiver].reference_point
        for set_id, metadata in data["metadata"].items()
    }
    return (
        list(data["observation_ids"]),
        np.array([float(epoch) for epoch in data["times"]]),
        [stations[set_id] for set_id in data["set_ids"]],
    )


def match_post_fit_weights(observation_dataset, post_fit):
    """Return a one-to-one mapping of observation id to Aegis row, failing on anything that does not match."""
    observation_ids, epochs, stations = observation_stations(observation_dataset)
    if len(observation_ids) != len(post_fit):
        raise ValueError(f"The dataset has {len(observation_ids)} observations, but Aegis has {len(post_fit)}.")
    matched_rows = {}
    for observation_id, epoch, station in zip(observation_ids, epochs, stations):
        candidates = post_fit.loc[post_fit["station"] == station]
        if candidates.empty:
            raise ValueError(f"Aegis has no observations of station {station}.")
        row_index = (candidates["tdb_seconds"] - epoch).abs().idxmin()
        row = post_fit.loc[row_index]
        ra, dec = observation_dataset.observation_value(observation_id)
        time_difference = abs(row["tdb_seconds"] - epoch)
        ra_difference = abs(row["ra"] - ra) * np.cos(dec) * ARCSEC_PER_RADIAN
        dec_difference = abs(row["dec"] - dec) * ARCSEC_PER_RADIAN
        if (time_difference > WEIGHT_MATCH_TIME_TOLERANCE or ra_difference > WEIGHT_MATCH_ANGLE_TOLERANCE
                or dec_difference > WEIGHT_MATCH_ANGLE_TOLERANCE):
            raise ValueError(
                f"Observation {observation_id} of station {station} does not match Aegis: {time_difference:.3f} s, "
                f'RA {ra_difference:.3f}", Dec {dec_difference:.3f}".')
        if row_index in matched_rows.values():
            raise ValueError(f"Two observations of station {station} match the same Aegis row.")
        matched_rows[observation_id] = row_index
    return matched_rows


def apply_post_fit_weights(observation_dataset, post_fit):
    """Replace the weight of every observation by the inverse of its Aegis post-fit covariance."""
    matched_rows = match_post_fit_weights(observation_dataset, post_fit)
    expected_covariances = {}
    for observation_id, row_index in matched_rows.items():
        row = post_fit.loc[row_index]
        declination = observation_dataset.observation_value(observation_id)[1]
        sigma_ra = row["sigma_ra"] / ARCSEC_PER_RADIAN
        sigma_dec = row["sigma_dec"] / ARCSEC_PER_RADIAN
        correlation = row["correlation"] if USE_POST_FIT_CORRELATION else 0.0
        observation_dataset.set_weight_block(
            [observation_id], [observation_id],
            angular_weight_block(declination, sigma_ra, sigma_dec, correlation),
        )
        expected_covariances[observation_id] = angular_covariance_block(declination, sigma_ra, sigma_dec, correlation)

    # The stored weights must return the covariances that they were built from
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    for observation_id, expected_covariance in expected_covariances.items():
        covariance = np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))
        if not np.allclose(covariance, expected_covariance, rtol=1.0e-8, atol=0.0):
            raise RuntimeError(f"The stored weight of observation {observation_id} does not match its covariance.")
    if USE_POST_FIT_CORRELATION and not vector_data.has_off_diagonal_weights:
        raise RuntimeError("The stored weights do not contain the post-fit correlations.")
    print(f"Applied Aegis post-fit weights to {len(matched_rows)} observations "
          f"(correlations {'on' if USE_POST_FIT_CORRELATION else 'off'}).", flush=True)
    return matched_rows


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

def perform_estimation(
        tracking_data,
        observation_start_epoch,
        observation_end_epoch,
        output_epoch,
        post_fit,
):
    """Estimate state of target asteroid.

    The propagation covers the observation interval and ``output_epoch`` (one epoch or a list of epochs), at which the
    estimated orbit is needed. With a fixed step from the estimation epoch, extending the propagation does not change
    the integration nodes over the observation arc, so it does not change the fit.
    """
    output_epochs = np.atleast_1d(np.asarray(output_epoch, dtype=float))

    # Set estimation epoch to mid-epoch of observations
    estimation_epoch = 0.5 * (observation_start_epoch + observation_end_epoch)

    # Extend both ends by the configured propagation buffer.
    first_epoch = min(observation_start_epoch, output_epochs.min()) - PROPAGATION_BUFFER
    final_epoch = max(observation_end_epoch, output_epochs.max()) + PROPAGATION_BUFFER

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
    propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[PROPAGATION_CENTRAL_BODY],
        acceleration_models=acceleration_models,
        bodies_to_integrate=[TARGET],
        initial_states=initial_guess,
        initial_time=estimation_epoch,
        integrator_settings=integrator_settings,
        termination_settings=termination_settings,
    )

    print("Creating and populating observation dataset.", flush=True)
    observation_dataset = observations.create_observation_dataset_from_tracking_data(
        tracking_data, bodies, apply_corrections=True)
    matched_rows = apply_post_fit_weights(observation_dataset, post_fit)

    # Use the installed Horizons ephemeris before propagation to compute prefit. Aegis
    # accepts every observation, so outliers above the sigma limit are only reported.
    simulators = observations_simulation_settings.create_observation_simulators(
        observation_model_settings(observation_dataset), bodies)
    observations.compute_residuals_and_dependent_variables(observation_dataset, simulators, bodies)
    prefit = observation_dataset.get_data(
        observations.observation_query.active, fields=("observation_ids", "residuals"), ordering="estimation")
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    prefit_outliers = sum(
        np.any(np.abs(np.asarray(residual, dtype=float)) > PREFIT_SIGMA_LIMIT * np.sqrt(
            np.diag(vector_data.inverse_weight_matrix_for_observation(observation_id))))
        for observation_id, residual in zip(prefit["observation_ids"], np.asarray(prefit["residuals"], dtype=float).reshape(-1, 2))
    )
    print(f"Horizons prefit: {prefit_outliers} out of {len(prefit['observation_ids'])} observations "
          f"exceed {PREFIT_SIGMA_LIMIT}σ (not rejected).", flush=True)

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
    return output, observation_dataset, estimator, matched_rows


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
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    table = pd.DataFrame({
        "observation_id": [observation_id for observation_id, _ in data["scalar_components"]],
        "epoch": epochs,
        "year": epoch_to_year(epochs),
        "date_utc": epoch_to_utc_date(epochs),
        "component": [component for _, component in data["scalar_components"]],
        "station": [stations[set_id] for set_id in set_ids],
        "residual": final_residuals(
            output, observation_dataset.observation_vector_data(include_rejected=True), data["scalar_components"]),
        "weight": np.asarray(data["weight_diagonal"]).reshape(-1),
    })
    # With correlated components, the marginal uncertainty is not the inverse root of the diagonal weight
    table["sigma"] = [
        np.sqrt(np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))[component, component])
        for observation_id, component in data["scalar_components"]
    ]
    table["normalized"] = table["residual"].to_numpy() / table["sigma"].to_numpy()
    return table


def compare_with_aegis(residuals, observation_dataset, post_fit, matched_rows):
    """Compare the on-sky residuals and the chi of every observation with the Aegis values."""
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    rows = []
    for observation_id, panel in residuals.groupby("observation_id", sort=False):
        row = post_fit.loc[matched_rows[observation_id]]
        residual = panel.sort_values("component")["residual"].to_numpy()
        covariance = np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))
        cos_dec = np.cos(observation_dataset.observation_value(observation_id)[1])
        rows.append({
            "station": row["station"],
            "res_ra": residual[0] * cos_dec * ARCSEC_PER_RADIAN,
            "res_dec": residual[1] * ARCSEC_PER_RADIAN,
            "aegis_res_ra": row["res_ra"],
            "aegis_res_dec": row["res_dec"],
            "chi": np.sqrt(residual @ np.linalg.solve(covariance, residual)),
            "aegis_chi": row["chi"],
        })
    comparison = pd.DataFrame(rows)
    rms = lambda values: np.sqrt(np.mean(np.square(values)))
    print(f"\nComparison with Aegis ({len(comparison)} observations), RMS [arcsec]:")
    print(f"  {'':8} {'tudat':>8} {'Aegis':>8} {'tudat - Aegis':>14}")
    for name, column in (("RA*cos", "res_ra"), ("Dec", "res_dec")):
        print(f"  {name:8} {rms(comparison[column]):8.4f} {rms(comparison['aegis_' + column]):8.4f} "
              f"{rms(comparison[column] - comparison['aegis_' + column]):14.4f}")
    print(f"  chi: tudat RMS {rms(comparison['chi']):.4f}, Aegis RMS {rms(comparison['aegis_chi']):.4f}, "
          f"largest tudat - Aegis {(comparison['chi'] - comparison['aegis_chi']).abs().max():.4f}")
    return comparison


def print_residual_summary(residuals):
    """Report the physical residual RMS."""
    values = residuals["residual"].to_numpy() * ARCSEC_PER_RADIAN
    rms = np.sqrt(np.mean(values**2))
    print(f"\n{DATASET_LABEL}: {len(values)} scalar residuals, RMS = {rms:.6g} arcsec")


def last_state_history(output):
    """Return the propagated state history from the last evaluated iteration."""
    return output.simulation_results_per_iteration[-1].dynamics_results.state_history_float


def scatter_by_station(axis, panel, column, x_column="date_utc"):
    """Plot the ten busiest stations, drawing the grey remainder first."""
    # Stable ties retain Counter's first-occurrence ordering and station colours.
    counts = panel["station"].value_counts(sort=False).sort_values(ascending=False, kind="stable")
    top_labels = counts.index[:10]
    other = panel.loc[~panel["station"].isin(top_labels)]
    if not other.empty:
        axis.scatter(other[x_column], other[column], s=9, alpha=0.55, color="lightgrey", label=f"Other ({len(other)})")
    colors = plt.get_cmap("tab10")
    for index, station in enumerate(top_labels):
        selected = panel.loc[panel["station"] == station]
        axis.scatter(selected[x_column], selected[column], s=11, alpha=0.8,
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


def compute_sky_rates(observation_dataset):
    """Compute the sky motion at each observation, from the observed angles of the station that made it.

    Observations of one station closer than TRACKLET_MAXIMUM_GAP form a tracklet, so that the rates include the parallax
    of that station. Each tracklet is fitted with a quadratic in time, or a line when it has fewer than four observations.

    Returns one row per observation: ra_dot and dec_dot in rad/s, ra_dot_sky (ra_dot * cos(dec)) and the total rate in arcsec/s.
    """
    observation_ids, epochs, stations = observation_stations(observation_dataset)
    table = pd.DataFrame({"observation_id": observation_ids, "epoch": epochs, "station": stations})
    angles = np.array([observation_dataset.observation_value(observation_id) for observation_id in observation_ids],
                      dtype=float)
    table["ra"], table["dec"] = np.unwrap(angles[:, 0]), angles[:, 1]
    table = table.sort_values("epoch", kind="stable").reset_index(drop=True)
    table["ra_dot"], table["dec_dot"] = np.nan, np.nan
    for station, station_rows in table.groupby("station", sort=False):
        tracklets = (station_rows["epoch"].diff() > TRACKLET_MAXIMUM_GAP).cumsum()
        for _, tracklet in station_rows.groupby(tracklets):
            if len(tracklet) < 2:
                raise ValueError(f"Station {station} has an isolated observation, whose rates cannot be computed.")
            degree = 2 if len(tracklet) >= 4 else 1
            times = tracklet["epoch"].to_numpy() - tracklet["epoch"].mean()
            for angle, rate in (("ra", "ra_dot"), ("dec", "dec_dot")):
                polynomial = np.polyfit(times, tracklet[angle].to_numpy(), degree)
                table.loc[tracklet.index, rate] = np.polyval(np.polyder(polynomial), times)
    table["ra_dot_sky"] = table["ra_dot"] * np.cos(table["dec"])
    table["rate"] = np.hypot(table["ra_dot_sky"], table["dec_dot"]) * ARCSEC_PER_RADIAN
    return table


def compute_along_cross_track_directions(sky_rates):
    """Return unit vectors (RA * cos(dec), Dec) along the sky motion, and 90 deg counterclockwise from it (east to north)."""
    along_track = np.column_stack([sky_rates["ra_dot_sky"], sky_rates["dec_dot"]]) / (
        sky_rates["rate"].to_numpy()[:, None] / ARCSEC_PER_RADIAN
    )
    cross_track = np.column_stack([-along_track[:, 1], along_track[:, 0]])
    return along_track, cross_track


def project_residuals_on_track(residuals, sky_rates, along_track, cross_track):
    """Project the on-sky residuals of each observation on the along-track and cross-track directions, in arcsec."""
    components = residuals.pivot(index="observation_id", columns="component", values="residual")
    observations = residuals.drop_duplicates("observation_id").set_index("observation_id")
    table = sky_rates[["observation_id", "epoch", "station", "rate"]].copy()
    table["year"] = observations.loc[table["observation_id"], "year"].to_numpy()
    table["date_utc"] = observations.loc[table["observation_id"], "date_utc"].to_numpy()
    on_sky = np.column_stack([
        components.loc[table["observation_id"], 0].to_numpy() * np.cos(sky_rates["dec"]),
        components.loc[table["observation_id"], 1].to_numpy(),
    ]) * ARCSEC_PER_RADIAN
    table["along_track"] = np.sum(on_sky * along_track, axis=1)
    table["cross_track"] = np.sum(on_sky * cross_track, axis=1)
    return table


def plot_track_residuals_versus_rate(track_residuals):
    """Plot the along-track and cross-track residuals against the rate of motion."""
    figure, axes = plt.subplots(2, 1, figsize=(11.7, 8.5), sharex=True, squeeze=False)
    figure.suptitle(f"{DATASET_LABEL}: residuals along and across the sky motion")
    for axis, column, name in zip(axes[:, 0], ("along_track", "cross_track"), ("Along-track", "Cross-track")):
        scatter_by_station(axis, track_residuals, column, x_column="rate")
        axis.set_xscale("log")
        axis.set_ylabel(f"{name} residual [arcsec]")
        axis.set_title(f"RMS = {np.sqrt(np.mean(track_residuals[column].to_numpy()**2)):.4g} arcsec")
        axis.legend(loc="best", fontsize=7)
    finish_figure(figure, axes, xlabel="Rate of motion [arcsec/s]")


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


def orbit_difference_rsw(output, estimator, epochs, horizons_states):
    """Return interpolated R/S/W differences with Horizons and propagated 1-sigma values in km.

    Same as in 2023_vd3_estimation_no_time_weights.py: the R/S/W frame is the one of the Horizons state at each epoch.
    """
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


def plot_results(output, estimator, residuals, track_residuals):
    """Plot the integration time steps, the residual table, the residuals along and across the sky motion, and the
    R/S/W orbit difference with respect to Horizons."""
    print("Creating time-step and residual figures...", flush=True)
    plot_time_steps(output)
    plot_residuals(residuals)
    plot_track_residuals_versus_rate(track_residuals)
    epochs = orbit_comparison_epochs(output)
    differences, sigmas = orbit_difference_rsw(output, estimator, epochs, horizons_states_at(epochs))
    plot_orbit_difference(epoch_to_year(epochs), differences, sigmas)


#####################################################################
#################   ORBIT SOLUTION AT THE AEGIS EPOCH   #############
#####################################################################


def load_aegis_orbit(path):
    """Read the epoch, equinoctial elements and covariance of the first record of an Aegis OEF orbit file."""
    time_scale_converter = time_representation.default_time_scale_converter()
    elements, epoch, covariance_entries = None, None, []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "EQU":
            if elements is not None:
                break
            elements = np.array([float(value) for value in fields[1:7]])
        elif fields[0] == "MJD" and epoch is None:
            if fields[2] != "TDT":
                raise ValueError(f"Unexpected time scale in {path}: {fields[2]}.")
            tt_seconds = (float(fields[1]) - 51544.5) * constants.JULIAN_DAY
            epoch = time_scale_converter.convert_time(
                time_representation.tt_scale, time_representation.tdb_scale, tt_seconds)
        elif fields[0] == "COV":
            covariance_entries.extend(float(value) for value in fields[1:])
    if elements is None or epoch is None or len(covariance_entries) != 21:
        raise ValueError(f"{path} does not contain a complete equinoctial orbit record.")
    # The file lists the upper triangle row by row
    covariance = np.zeros((6, 6))
    covariance[np.triu_indices(6)] = covariance_entries
    covariance = covariance + covariance.T - np.diag(np.diag(covariance))
    return {"epoch": epoch, "elements": elements, "covariance": covariance}


def equinoctial_frame_vectors(p, q):
    """Return the in-plane unit vectors of the equinoctial frame."""
    scale = 1.0 + p**2 + q**2
    return (np.array([1.0 - p**2 + q**2, 2.0 * p * q, -2.0 * p]) / scale,
            np.array([2.0 * p * q, 1.0 + p**2 - q**2, 2.0 * q]) / scale)


def equinoctial_to_cartesian(elements):
    """Convert (a, e sin(LP), e cos(LP), tan(i/2) sin(LN), tan(i/2) cos(LN), mean long. [deg]) to a state in au, au/day."""
    a, h, k, p, q, mean_longitude = elements
    mean_longitude = np.deg2rad(mean_longitude)
    eccentric_longitude = mean_longitude
    for _ in range(50):
        eccentric_longitude -= (
            eccentric_longitude + h * np.cos(eccentric_longitude) - k * np.sin(eccentric_longitude) - mean_longitude
        ) / (1.0 - h * np.sin(eccentric_longitude) - k * np.cos(eccentric_longitude))
    sin_f, cos_f = np.sin(eccentric_longitude), np.cos(eccentric_longitude)
    b = 1.0 / (1.0 + np.sqrt(1.0 - h**2 - k**2))
    mean_motion = GAUSS_GRAVITATIONAL_CONSTANT / a**1.5
    radius = a * (1.0 - k * cos_f - h * sin_f)
    x = a * ((1.0 - h**2 * b) * cos_f + h * k * b * sin_f - k)
    y = a * ((1.0 - k**2 * b) * sin_f + h * k * b * cos_f - h)
    x_rate = a**2 * mean_motion / radius * (h * k * b * cos_f - (1.0 - h**2 * b) * sin_f)
    y_rate = a**2 * mean_motion / radius * ((1.0 - k**2 * b) * cos_f - h * k * b * sin_f)
    f, g = equinoctial_frame_vectors(p, q)
    return np.concatenate([x * f + y * g, x_rate * f + y_rate * g])


def cartesian_to_equinoctial(state):
    """Convert a state in au, au/day to the element set of :func:`equinoctial_to_cartesian`."""
    gravitational_parameter = GAUSS_GRAVITATIONAL_CONSTANT**2
    position, velocity = state[:3], state[3:]
    radius = np.linalg.norm(position)
    a = 1.0 / (2.0 / radius - velocity @ velocity / gravitational_parameter)
    angular_momentum = np.cross(position, velocity)
    normal = angular_momentum / np.linalg.norm(angular_momentum)
    p, q = normal[0] / (1.0 + normal[2]), -normal[1] / (1.0 + normal[2])
    f, g = equinoctial_frame_vectors(p, q)
    eccentricity_vector = np.cross(velocity, angular_momentum) / gravitational_parameter - position / radius
    k, h = eccentricity_vector @ f, eccentricity_vector @ g
    x, y = position @ f, position @ g
    b = 1.0 / (1.0 + np.sqrt(1.0 - h**2 - k**2))
    scale = a * np.sqrt(1.0 - h**2 - k**2)
    sin_f = h + ((1.0 - h**2 * b) * y - h * k * b * x) / scale
    cos_f = k + ((1.0 - k**2 * b) * x - h * k * b * y) / scale
    eccentric_longitude = np.arctan2(sin_f, cos_f)
    mean_longitude = eccentric_longitude + h * cos_f - k * sin_f
    return np.array([a, h, k, p, q, np.rad2deg(mean_longitude) % 360.0])


def equinoctial_difference(elements, reference_elements):
    """Subtract two equinoctial element sets, wrapping the mean longitude to [-180, 180) deg."""
    difference = elements - reference_elements
    difference[5] = (difference[5] + 180.0) % 360.0 - 180.0
    return difference


def state_at_epoch(output, epoch):
    """Return the heliocentric J2000 state of the last evaluated iteration, in SI units."""
    state_interpolator = interpolators.create_one_dimensional_vector_interpolator(
        last_state_history(output), interpolators.lagrange_interpolation(8)
    )
    return np.asarray(state_interpolator.interpolate(epoch))


def heliocentric_ecliptic_elements(heliocentric_state, epoch, sun_gravitational_parameter):
    """Convert a heliocentric J2000 (equatorial) state to ecliptic elements: a, e, i, w, om, M (SI, rad)."""
    rotation = spice.compute_rotation_matrix_between_frames(FRAME_ORIENTATION, "ECLIPJ2000", epoch)
    ecliptic_state = np.concatenate([rotation @ heliocentric_state[:3], rotation @ heliocentric_state[3:]])
    # Tudat ordering: a, e, i, argument of periapsis, longitude of the ascending node, true anomaly
    keplerian_state = element_conversion.cartesian_to_keplerian(ecliptic_state, sun_gravitational_parameter)
    mean_anomaly = element_conversion.true_to_mean_anomaly(keplerian_state[1], keplerian_state[5])
    elements = np.array(keplerian_state)
    elements[3:5] = np.mod(elements[3:5], 2.0 * np.pi)
    elements[5] = np.mod(mean_anomaly, 2.0 * np.pi)
    return elements


def compare_orbit_with_aegis(output, estimator, aegis):
    """Compare the estimated orbit and its uncertainty with the Aegis solution, at the Aegis epoch."""
    epoch = aegis["epoch"]
    rotation = spice.compute_rotation_matrix_between_frames(FRAME_ORIENTATION, "ECLIPJ2000", epoch)
    state_rotation = np.block([[rotation, np.zeros((3, 3))], [np.zeros((3, 3)), rotation]])
    astronomical_unit = constants.ASTRONOMICAL_UNIT
    si_to_au = np.diag([1.0 / astronomical_unit] * 3 + [constants.JULIAN_DAY / astronomical_unit] * 3)
    to_ecliptic_au = si_to_au @ state_rotation

    # Estimated state and covariance, in the Aegis frame and units
    state = to_ecliptic_au @ state_at_epoch(output, epoch)
    state_covariance = to_ecliptic_au @ np.asarray(estimation_analysis.propagate_covariance(
        output.covariance, estimator.state_transition_interface, [epoch],
    )[epoch]) @ to_ecliptic_au.T
    elements = cartesian_to_equinoctial(state)
    jacobian = np.zeros((6, 6))
    for index, step in enumerate((1.0e-7,) * 3 + (1.0e-9,) * 3):
        perturbation = np.zeros(6)
        perturbation[index] = step
        jacobian[:, index] = equinoctial_difference(
            cartesian_to_equinoctial(state + perturbation), cartesian_to_equinoctial(state - perturbation)
        ) / (2.0 * step)
    covariance = jacobian @ state_covariance @ jacobian.T

    difference = equinoctial_difference(elements, aegis["elements"])
    aegis_sigma = np.sqrt(np.diag(aegis["covariance"]))
    sigma = np.sqrt(np.diag(covariance))
    print(f"\nOrbit at the Aegis epoch ({time_representation.DateTime.from_epoch(epoch).to_iso_string()[:19]} TDB), "
          f"heliocentric mean ecliptic J2000:")
    print(f"  {'':17} {'tudat':>16} {'Aegis':>16} {'tudat - Aegis':>14} {'tudat 1-sigma':>14} "
          f"{'Aegis 1-sigma':>14} {'diff/Aegis':>11}")
    for index, name in enumerate(AEGIS_ELEMENT_NAMES):
        print(f"  {name:17} {elements[index]:16.10f} {aegis['elements'][index]:16.10f} {difference[index]:14.3e} "
              f"{sigma[index]:14.3e} {aegis_sigma[index]:14.3e} {difference[index] / aegis_sigma[index]:11.3f}")
    print(f"  Mahalanobis distance: {np.sqrt(difference @ np.linalg.solve(aegis['covariance'], difference)):.3f} "
          f"(Aegis covariance), {np.sqrt(difference @ np.linalg.solve(covariance, difference)):.3f} (tudat covariance)")

    # State difference and uncertainties in the radial/along-track/cross-track frame of the Aegis orbit
    aegis_state = equinoctial_to_cartesian(aegis["elements"])
    to_rsw = inertial_to_rsw_rotation_matrix(np.linalg.solve(si_to_au, aegis_state))
    state_difference = np.linalg.solve(si_to_au, state - aegis_state)
    jacobian_inverse = np.linalg.inv(jacobian)
    aegis_state_covariance = jacobian_inverse @ aegis["covariance"] @ jacobian_inverse.T
    to_si = np.linalg.inv(si_to_au)
    position_sigma = np.sqrt(np.diag(to_rsw @ (to_si @ state_covariance @ to_si.T)[:3, :3] @ to_rsw.T))
    aegis_position_sigma = np.sqrt(np.diag(to_rsw @ (to_si @ aegis_state_covariance @ to_si.T)[:3, :3] @ to_rsw.T))
    position_difference = to_rsw @ state_difference[:3]
    velocity_difference = to_rsw @ state_difference[3:]
    print("  Heliocentric state, tudat - Aegis (tudat 1-sigma, Aegis 1-sigma):")
    for component, name in enumerate(("R", "S", "W")):
        print(f"    {name}: {position_difference[component] / 1000.0:10.3f} km "
              f"({position_sigma[component] / 1000.0:.3f} km, {aegis_position_sigma[component] / 1000.0:.3f} km), "
              f"{velocity_difference[component] * 1e3:10.4f} mm/s")
    print(f"  Position difference: {np.linalg.norm(position_difference) / 1000.0:.3f} km")


def export_orbit_solution(output, aegis, appendix_str=""):
    """Save the estimated orbit at the Aegis epoch."""
    epoch = aegis["epoch"]
    heliocentric_state = state_at_epoch(output, epoch)
    sun_gravitational_parameter = spice.get_body_gravitational_parameter("Sun")
    elements = heliocentric_ecliptic_elements(heliocentric_state, epoch, sun_gravitational_parameter)

    solution = {
        "target": TARGET,
        "dataset": DATASET_LABEL,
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
        # Non-gravitational accelerations are not part of the dynamical model
        "A1": 0.0,
        "A2": 0.0,
        "heliocentric_state_j2000": [float(value) for value in heliocentric_state],
    }
    orbit_solution_path = ORBIT_SOLUTION_PATH.with_name(ORBIT_SOLUTION_PATH.stem + appendix_str + ".json")
    orbit_solution_path.write_text(json.dumps(solution, indent=2))
    print(f"Saved the orbit solution to {orbit_solution_path}")


def jpl_orbit_solution_epoch():
    """Epoch of the JPL orbit solution in the SBDB [s since J2000 TDB], as in 2023_vd3_estimation_no_time_weights.py."""
    orbit = SBDBquery(TARGET, full_precision=True)["orbit"]
    # The SBDB gives the epoch as Julian day (TDB)
    return time_representation.julian_day_to_seconds_since_epoch(float(orbit["epoch"].value))


def main():
    """Estimate the orbit of the target from MPC astrometry and compare it with Aegis, with 80-column and ADES times."""
    global DATASET_LABEL
    print(f"Starting estimation of {TARGET}", flush=True)
    spice.load_standard_kernels()
    for kernel in SB441_N16_KERNELS:
        spice.load_kernel(str(Path(get_spice_kernel_path()) / kernel))
    astrometry = {
        "OBS80": load_mpc_astrometry(),
        "ADES": load_mpc_ades_astrometry(),
    }
    post_fit = load_post_fit_weights(POST_FIT_WEIGHTS_PATH)
    # The estimated orbit is compared and exported at the epoch of the Aegis orbit solution
    aegis_orbit = load_aegis_orbit(AEGIS_ORBIT_PATH)
    # The propagation is also extended to the epoch of the JPL orbit solution (2026), as in
    # 2023_vd3_estimation_no_time_weights.py, so that the orbit difference with Horizons covers the same interval
    jpl_epoch = jpl_orbit_solution_epoch()
    print(f"First and last observation epochs, ADES - 80-column: "
          f"{astrometry['ADES'][1] - astrometry['OBS80'][1]:.4f} s, {astrometry['ADES'][2] - astrometry['OBS80'][2]:.4f} s")

    # Same estimation, comparison with Aegis and figures for each version of the time tags. DATASET_LABEL is used in
    # the printouts, figure titles and exported file of each run.
    for appendix_str, (tracking_data, observation_start_epoch, observation_end_epoch) in astrometry.items():
        DATASET_LABEL = DATASET_LABELS[appendix_str]
        print(f"\nRunning estimation for: {DATASET_LABEL}...", flush=True)
        output, dataset, estimator, matched_rows = perform_estimation(
            tracking_data, observation_start_epoch, observation_end_epoch, [aegis_orbit["epoch"], jpl_epoch], post_fit,
        )
        residuals = residual_table(output, dataset)
        print_residual_summary(residuals)
        compare_with_aegis(residuals, dataset, post_fit, matched_rows)
        compare_orbit_with_aegis(output, estimator, aegis_orbit)
        export_orbit_solution(output, aegis_orbit, appendix_str=appendix_str)
        sky_rates = compute_sky_rates(dataset)
        along_track, cross_track = compute_along_cross_track_directions(sky_rates)
        track_residuals = project_residuals_on_track(residuals, sky_rates, along_track, cross_track)
        plot_results(output, estimator, residuals, track_residuals)
    # Figures of both runs, shown together (or saved to one PDF)
    show_or_save_figures()


if __name__ == "__main__":
    # Keep Python progress visible in terminals, IDE consoles and redirected logs.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    main()
