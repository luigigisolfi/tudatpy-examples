"""
# Orbit determination of 2023 VD3, and sampling of its line of variations

This script estimates the orbit of 2023 VD3 from its astrometry, with both the MPC 80-column ("OBS80") and the ADES
formats of the observations, which differ in their time tags (and in the precision of the angles). Three orbit
solutions can be computed, selected with SOLUTION:

* "jpl_published": the observations of all stations except C40 (which JPL excludes), with the VFCC17 weights computed by
  tudat (Veres et al. 2017), without time uncertainties. Outliers are rejected by tudat: Horizons prefit residuals above
  3 sigma, and the Carpino outlier rejection during the fit.
* "neocc_published": the solution published by the ESA NEOCC, without time uncertainties: all 94 observations, with the
  weights and the selection of its residual file NEOCC_PUBLISHED_RWO_PATH (VFCC17 weights with the OrbFit corrections for
  most stations, and the uncertainties of the ADES records for F65, V37, V28 and Q63). The 4 observations that NEOCC
  rejects are rejected, without any other outlier rejection.
* "neocc_unpublished": the NEOCC (Aegis) solution with time uncertainties: all 94 observations, with the adopted
  uncertainties and correlation (sigRA, sigDec, sigCorr), the time uncertainties (sigTime) and the biases (biasRA,
  biasDec, biasTime) of its ADES residual file NEOCC_UNPUBLISHED_RWO_PATH, without star-catalog corrections. The weights
  are built by tudat when the observation dataset is created: the time uncertainty of each observation is added to its
  covariance along the rates of right ascension and declination, computed from the reference trajectory of the target
  in the environment (the JPL ephemeris, see REFERENCE_EPHEMERIS_SOURCE), so that a single fit is needed. The weights
  are checked against the post-fit uncertainties of Aegis. Aegis accepts all observations, so none is rejected.

Version 2 of 2023_vd3_estimation_and_lov.py: the weights of "neocc_unpublished" are built by tudat (read_ades_data for
the ADES format, ADES weight columns of the 80-column table otherwise) instead of by this script, and the output files
carry OUTPUT_TAG, so that they do not replace those of version 1.

For each format, the script:

1. estimates the orbit, and compares it with the JPL orbit solution and with Horizons;
2. with COMPARE_WITH_AEGIS, compares it with the Aegis orbit (and, for "neocc_unpublished", the residuals with the Aegis
   residuals), and also saves it at the epoch of the Aegis orbit;
3. saves it, with its covariance, at the epoch of the JPL orbit solution, for the target plane scripts;
4. with COMPUTE_LOV, samples its line of variations (for the formats in LOV_DATASETS) and saves each LOV solution.

Output files (as those of version 1, read by target_plane_2023VD3.py and target_plane_2023vd3_lov.py, with OUTPUT_TAG
after the solution name):
* tudat_orbit_solution_2023 VD3_<solution>_v2_<OBS80|ADES>.json, at the epoch of the JPL orbit solution;
* tudat_orbit_solution_2023 VD3_<solution>_v2_<OBS80|ADES>_aegis_epoch.json, at the epoch of the Aegis orbit;
* tudat_lov_solutions_2023 VD3_<solution>_v2_<OBS80|ADES>/, one file per LOV solution.
"""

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
from tudatpy.data_input.tracking_data import (
    AdesUncertaintySettings, AdesWeightingMethod, MissingAdesUncertaintyHandling, MissingPreferredAdesFieldsHandling,
    get_tracking_data_epoch_bounds,
)
from tudatpy.data_input.tracking_data.mpc import BatchMPC
from tudatpy.data_input.tracking_data.optical_utilities import optical_table_to_tracking_data, read_astropy_optical_data
from tudatpy.dynamics import (
    environment_setup, parameters, parameters_setup, propagation_setup, simulator,
)
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observations_setup import observations_simulation_settings
from tudatpy.math import interpolators
from tudatpy.data_input.resource_paths import get_spice_kernel_path
from tudatpy.data_input.tracking_data.ades import parse_ades_file, read_ades_data


# Name of Asteroid whose orbit is to be estimated
TARGET = "2023 VD3"
HORIZONS_TARGET = f"{TARGET};"

#####################################################################
#################   ORBIT SOLUTIONS   ###############################
#####################################################################

FOLDER = Path(__file__).parent
ADES_OBSERVATIONS_PATH = str(FOLDER / "2023VD3.obs_xml")  # ADES astrometry, with the original time tags
NEOCC_PUBLISHED_RWO_PATH = FOLDER / "2023VD3.rwo"  # NEOCC published solution (OrbFit residual file)
NEOCC_UNPUBLISHED_RWO_PATH = FOLDER / "2023VD3.rwo_xml"  # NEOCC solution with time uncertainties (ADES residual file)
MATCH_TIME_TOLERANCE = 1.0  # [s] largest time difference between an observation and its NEOCC record
MATCH_ANGLE_TOLERANCE = 0.5  # [arcsec] largest RA * cos(dec) or Dec difference between them
# Largest differences between the uncertainties of the weights built by tudat and the post-fit ones of Aegis. The file
# rounds the post-fit sigmas to 1e-4 arcsec (up to 2.5e-4 relative for the smallest, 0.2 arcsec), and the rates of the
# reference trajectory (JPL, geometric) differ slightly from those of the Aegis orbit
POST_FIT_SIGMA_TOLERANCE = 1.0e-3  # [-] relative difference of sigma_ra, sigma_dec with sigRA_post, sigDec_post
POST_FIT_CORRELATION_TOLERANCE = 1.0e-3  # [-] difference of the correlation with sigCorr_post

SOLUTIONS = {
    "jpl_published": {
        "label": "JPL published (VFCC17, no C40)",
        "excluded_stations": ["C40"],
        "weights": "vfcc17",
        "outlier_rejection": True,
    },
    "neocc_published": {
        "label": "NEOCC published (no time uncertainties)",
        "excluded_stations": [],
        "weights": "neocc_published",
        "outlier_rejection": False,
    },
    "neocc_unpublished": {
        "label": "NEOCC unpublished (time uncertainties)",
        "excluded_stations": [],
        "weights": "neocc_unpublished",
        "outlier_rejection": False,
    },
}
DATA_FORMATS = ("OBS80", "ADES")
OUTPUT_TAG = "_v2"  # appended to the solution name in the output files, to keep them apart from those of version 1


def check_solution(solution):
    """Raise an error for an unknown solution name."""
    if solution not in SOLUTIONS:
        raise ValueError(f"Unknown orbit solution '{solution}' (use one of {list(SOLUTIONS)})")


def orbit_solution_file_name(target, solution, data_format, suffix=""):
    """Name of the JSON file of an orbit solution, e.g. 'tudat_orbit_solution_2023 VD3_neocc_published_v2_ADES.json'."""
    return f"tudat_orbit_solution_{target}_{solution}{OUTPUT_TAG}_{data_format}{suffix}.json"


def lov_solutions_folder_name(target, solution, data_format):
    """Name of the folder of the line of variations of an orbit solution."""
    return f"tudat_lov_solutions_{target}_{solution}{OUTPUT_TAG}_{data_format}"


#####################################################################
#################   ASTROMETRY   ####################################
#####################################################################


def load_astrometry(solution, data_format, target):
    """Tracking data and TDB interval of the astrometry of a solution, in the given format ("OBS80" or "ADES").

    For "jpl_published" and "neocc_published", the weights are the VFCC17 weights computed by tudat, with star-catalog
    corrections; for "neocc_published", the weights are replaced by the NEOCC weights once the observation dataset is
    created (apply_solution_weights). For "neocc_unpublished", the tracking data carries the adopted uncertainties, time
    uncertainties and biases of the Aegis residual file (load_neocc_unpublished_astrometry), from which tudat builds the
    weights when the observation dataset is created. The stations excluded by the solution are removed from both formats,
    so that the two contain the same observations.
    """
    check_solution(solution)
    if SOLUTIONS[solution]["weights"] == "neocc_unpublished":
        tracking_data = load_neocc_unpublished_astrometry(data_format, target)
        first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
        return tracking_data, float(first_epoch), float(last_epoch)
    excluded_stations = SOLUTIONS[solution]["excluded_stations"]
    if data_format == "OBS80":
        batch = BatchMPC()
        batch.get_observations([target], use_mpc80_format=True)
        if excluded_stations:
            batch.filter(observatories_exclude=excluded_stations)
        print(f"Loaded {len(batch.table)} MPC 80-column optical observations.", flush=True)
        tracking_data, _ = optical_table_to_tracking_data(
            batch.table,
            vfcc17_weights=True,  # Veres weights
            add_star_catalog_corrections=True,  # Correct for catalog biases
        )
    elif data_format == "ADES":
        # Excluded stations removed in between
        ades_table = parse_ades_file(str(ADES_OBSERVATIONS_PATH))
        if excluded_stations:
            keep = np.array([str(station) not in excluded_stations for station in ades_table["observatory"]])
            ades_table = ades_table[keep]
        print(f"Loaded {len(ades_table)} ADES optical observations.", flush=True)
        tracking_data, _ = read_astropy_optical_data(
            ades_table,
            in_degrees=False,
            vfcc17_weights=True,  # Veres weights
            add_star_catalog_corrections=True,  # Correct for catalog biases
        )
    else:
        raise ValueError(f"Unknown data format '{data_format}' (use one of {DATA_FORMATS})")
    first_epoch, last_epoch = get_tracking_data_epoch_bounds(tracking_data)
    return tracking_data, float(first_epoch), float(last_epoch)


# Columns of the ADES residual fields of the Aegis file (adopted uncertainties and biases), under the names of the ADES
# weight columns read by the optical tracking-data conversion: sigRA (of RA*cos(Dec)), sigDec [arcsec] and sigCorr give the
# weights, sigTime [s] the time uncertainty, and biasRA (of RA*cos(Dec)), biasDec [arcsec] and biasTime [s] the biases
AEGIS_WEIGHT_COLUMNS = {"sigRA": "rmsRA", "sigDec": "rmsDec", "sigCorr": "rmsCorr", "sigTime": "rmsTime",
                        "biasRA": "biasRA", "biasDec": "biasDec", "biasTime": "biasTime"}


def load_neocc_unpublished_astrometry(data_format, target):
    """Tracking data of the NEOCC solution with time uncertainties, with the weights and biases of its residual file.

    Every observation gets the adopted uncertainties (sigRA, sigDec, sigCorr) and time uncertainty (sigTime) of the Aegis
    residual file as it is given, and its biases (biasRA, biasDec, biasTime), without star-catalog corrections. From
    these, tudat builds the weight of each observation when the observation dataset is created: the inverse of the
    covariance of the adopted uncertainties, with sigTime^2 r r^T added, r being the rates of right ascension and
    declination computed from the environment (TrackingDataWeightSettings.set_time_uncertainties).

    * "ADES": the residual file is read with read_ades_data, using the residual fields. Its observations are those of
      ADES_OBSERVATIONS_PATH (same stations, times and angles, in the same order).
    * "OBS80": the MPC 80-column observations, each with the uncertainties and biases of its record of the residual
      file (same station, time within MATCH_TIME_TOLERANCE and angles within MATCH_ANGLE_TOLERANCE), as the ADES weight
      columns of the optical table.
    """
    path = str(NEOCC_UNPUBLISHED_RWO_PATH)
    if data_format == "ADES":
        # Every observation must have residual fields with adopted uncertainties
        uncertainty_settings = AdesUncertaintySettings(
            missing_preferred_fields=MissingPreferredAdesFieldsHandling.throw_exception_for_missing_fields,
            weighting_method=AdesWeightingMethod.uncertainty_weights,
            missing_uncertainties=MissingAdesUncertaintyHandling.throw_exception_for_missing_uncertainty,
        )
        tracking_data, _ = read_ades_data(path, use_residual_fields=True, uncertainty_settings=uncertainty_settings)
        print(f"Loaded the ADES optical observations of {path}, with the uncertainties and biases of its residual fields.",
              flush=True)
        return tracking_data
    if data_format != "OBS80":
        raise ValueError(f"Unknown data format '{data_format}' (use one of {DATA_FORMATS})")

    batch = BatchMPC()
    batch.get_observations([target], use_mpc80_format=True)
    mpc_table = batch.table.copy()
    residual_fields = parse_ades_file(path).to_pandas()
    if not {"sigRA", "sigDec"} <= set(residual_fields.columns):
        raise ValueError(f"{path} has no adopted uncertainties (sigRA, sigDec).")
    residual_fields = residual_fields.reindex(columns=residual_fields.columns.union(list(AEGIS_WEIGHT_COLUMNS), sort=False))
    if len(mpc_table) != len(residual_fields):
        raise ValueError(f"The MPC 80-column file has {len(mpc_table)} observations, but {path} has {len(residual_fields)}.")
    # Record of the residual file of each 80-column observation
    matched_records = []
    for index, observation in mpc_table.iterrows():
        station = str(observation["observatory"])
        candidates = residual_fields.loc[residual_fields["observatory"].astype(str) == station]
        if candidates.empty:
            raise ValueError(f"{path} has no observations of station {station}.")
        record = (candidates["epoch_seconds_UTC"] - float(observation["epoch_seconds_UTC"])).abs().idxmin()
        time_difference = abs(residual_fields.loc[record, "epoch_seconds_UTC"] - float(observation["epoch_seconds_UTC"]))
        ra_difference = (abs(np.angle(np.exp(1j * (residual_fields.loc[record, "RA"] - float(observation["RA"])))))
                         * np.cos(float(observation["DEC"])) * ARCSEC_PER_RADIAN)
        dec_difference = abs(residual_fields.loc[record, "DEC"] - float(observation["DEC"])) * ARCSEC_PER_RADIAN
        if (time_difference > MATCH_TIME_TOLERANCE or ra_difference > MATCH_ANGLE_TOLERANCE
                or dec_difference > MATCH_ANGLE_TOLERANCE):
            raise ValueError(f"The 80-column observation of station {station} at {observation['epoch_seconds_UTC']} s "
                             f'does not match {path}: {time_difference:.3f} s, RA {ra_difference:.3f}", '
                             f'Dec {dec_difference:.3f}".')
        matched_records.append(record)
    if len(set(matched_records)) != len(matched_records):
        raise ValueError(f"The 80-column observations and the records of {path} do not match one to one.")
    for column, weight_column in AEGIS_WEIGHT_COLUMNS.items():
        mpc_table[weight_column] = residual_fields.loc[matched_records, column].to_numpy(dtype=float)
    print(f"Loaded {len(mpc_table)} MPC 80-column optical observations, with the uncertainties and biases of {path}.",
          flush=True)
    tracking_data, _ = optical_table_to_tracking_data(mpc_table, ades_weights=True, time_uncertainties=True)
    return tracking_data

#####################################################################
#################   NEOCC WEIGHTS   #################################
#####################################################################


def utc_seconds_to_tdb(utc_seconds):
    """Convert seconds since J2000 in UTC to seconds since J2000 in TDB."""
    return time_representation.default_time_scale_converter().convert_time(
        time_representation.utc_scale, time_representation.tdb_scale, utc_seconds)


def read_neocc_published_rwo(path=NEOCC_PUBLISHED_RWO_PATH):
    """Observations of a NEOCC (OrbFit) residual file: station, epoch, angles, uncertainties and selection.

    Each record gives the UTC epoch as year, month and fraction of day, the right ascension (h, min, s) and declination
    (deg, arcmin, arcsec), and for each of them the a-priori uncertainty (RMS, in arcsec on the sky) used in the fit, as
    well as the selection flag (1: used in the fit, 0: rejected). There are no correlations.
    """
    rows = []
    in_header = True
    for line in Path(path).read_text().splitlines():
        if in_header:
            in_header = not line.startswith("END_OF_HEADER")
            continue
        if not line.strip() or line.startswith("!"):
            continue
        fields = line.split()
        # The note column (after the observation type) is empty for some records
        index = 3 if (fields[3].isdigit() and len(fields[3]) == 4) else 4
        year, month, day = int(fields[index]), int(fields[index + 1]), float(fields[index + 2])
        utc_seconds = (pd.Timestamp(year=year, month=month, day=1) + pd.to_timedelta(day - 1.0, unit="D")
                       - pd.Timestamp("2000-01-01T12:00:00")).total_seconds()
        hours, minutes, seconds = (float(value) for value in fields[index + 4:index + 7])
        declination_field = fields[index + 12]
        sign = -1.0 if declination_field.startswith("-") else 1.0
        degrees, arcminutes, arcseconds = abs(float(declination_field)), float(fields[index + 13]), float(fields[index + 14])
        rows.append({
            "station": fields[-4],
            "tdb_seconds": utc_seconds_to_tdb(utc_seconds),
            "ra": np.deg2rad(15.0 * (hours + minutes / 60.0 + seconds / 3600.0)),
            "dec": np.deg2rad(sign * (degrees + arcminutes / 60.0 + arcseconds / 3600.0)),
            "sigma_ra": float(fields[index + 8]),
            "sigma_dec": float(fields[index + 16]),
            "correlation": 0.0,
            "selected": fields[-2] == "1",
        })
    return check_weights_table(pd.DataFrame(rows), path)

def read_neocc_unpublished_rwo_xml(path=NEOCC_UNPUBLISHED_RWO_PATH):
    """Records of the NEOCC (Aegis) ADES residual file with time uncertainties: selection, residuals and post-fit weights.

    The epochs and angles are read with parse_ades_file, and the selection flags, residuals and post-fit uncertainties
    (sigRA_post, sigDec_post, sigCorr_post), which it does not return, with read_aegis_records. The weights themselves
    are built by tudat from the tracking data (load_neocc_unpublished_astrometry); this table is used to match the
    observations to the records, to reject the observations that Aegis rejects, to check the weights against the post-fit
    uncertainties (check_aegis_post_fit_weights) and to compare the residuals (compare_with_aegis).
    """
    ades_table = parse_ades_file(str(path)).to_pandas()
    records = read_aegis_records(path)
    table = pd.DataFrame({
        "station": ades_table["observatory"].astype(str),
        # ADES times are UTC
        "tdb_seconds": [utc_seconds_to_tdb(utc_seconds) for utc_seconds in ades_table["epoch_seconds_UTC"]],
        "ra": ades_table["RA"] % (2.0 * np.pi),
        "dec": ades_table["DEC"],
    })
    check_same_records(records, table, path)
    for column in ("selected", "res_ra", "res_dec", "sigma_ra_post", "sigma_dec_post", "correlation_post"):
        table[column] = records[column].to_numpy()
    if table.empty:
        raise ValueError(f"{path} contains no observations.")
    if not ((table["sigma_ra_post"] > 0.0) & (table["sigma_dec_post"] > 0.0)
            & (table["correlation_post"].abs() < 1.0)).all():
        raise ValueError(f"{path} contains invalid post-fit uncertainties or correlations.")
    return table


def read_aegis_records(path=NEOCC_UNPUBLISHED_RWO_PATH):
    """Fields of the Aegis residual file that parse_ades_file does not return, one row per record in the order of the file.

    These are the selection flag (selAst: A or a accepted, D or d deleted) and the residuals resRA, resDec [arcsec,
    RA*cos(Dec) and Dec] of the Optical Residuals Group, and the post-fit uncertainties that Aegis writes in localUse (not
    part of the ADES standard): the adopted ones (sigRA, sigDec, sigCorr) with the time uncertainty sigTime added along
    the sky motion of its orbit, as sigRA_post, sigDec_post [arcsec] and sigCorr_post. The station and angles of each
    record are returned too, to check that the records line up with other tables of the file (check_same_records).
    """
    rows = []
    for optical in ElementTree.parse(path).getroot().iter("optical"):
        local_use = optical.find("localUse")
        record = f"The record of station {optical.findtext('stn')} at {optical.findtext('obsTime')} in {path}"
        residual_fields = [optical.findtext(field) for field in ("selAst", "resRA", "resDec")]
        if None in residual_fields:
            raise ValueError(f"{record} has no selection flag or residuals (selAst, resRA, resDec).")
        post_fit = [None if local_use is None else local_use.findtext(field)
                    for field in ("sigRA_post", "sigDec_post", "sigCorr_post")]
        if None in post_fit:
            raise ValueError(f"{record} has no post-fit uncertainties (localUse).")
        rows.append({
            "station": optical.findtext("stn"),
            "ra": np.deg2rad(float(optical.findtext("ra"))),
            "dec": np.deg2rad(float(optical.findtext("dec"))),
            "selected": residual_fields[0].strip() in ("A", "a"),
            "res_ra": float(residual_fields[1]),
            "res_dec": float(residual_fields[2]),
            "sigma_ra_post": float(post_fit[0]),
            "sigma_dec_post": float(post_fit[1]),
            "correlation_post": float(post_fit[2]),
        })
    return pd.DataFrame(rows)


def check_same_records(records, table, path):
    """Check that two tables of the records of path (with station, ra and dec [rad]) list them in the same order."""
    if len(records) != len(table):
        raise ValueError(f"Two tables of the records of {path} have {len(records)} and {len(table)} rows.")
    ra_difference = np.abs(np.angle(np.exp(1j * (records["ra"].to_numpy() - table["ra"].to_numpy()))))
    dec_difference = np.abs(records["dec"].to_numpy() - table["dec"].to_numpy())
    misaligned = ((records["station"].astype(str).to_numpy() != table["station"].astype(str).to_numpy())
                  | (ra_difference > 1.0e-8) | (dec_difference > 1.0e-8))
    if misaligned.any():
        raise ValueError(f"Two tables of the records of {path} are not in the same order "
                         f"(first different record: {int(np.argmax(misaligned))}).")


def check_aegis_post_fit_weights(observation_dataset, table, matched_rows):
    """Check that the weights of the observation dataset are those that Aegis used in its fit (its post-fit uncertainties).

    The covariance of each observation (the inverse of its weight block, of RA and Dec [rad]), built by tudat from the
    adopted and time uncertainties, is converted to the uncertainties of RA*cos(Dec) and Dec [arcsec] and their
    correlation, and compared with sigRA_post, sigDec_post and sigCorr_post of its record (matched_rows maps the
    observation ids to the rows of table, see read_neocc_unpublished_rwo_xml). Fails if an uncertainty differs by more
    than POST_FIT_SIGMA_TOLERANCE (relative), or a correlation by more than POST_FIT_CORRELATION_TOLERANCE. Returns the
    table of the two sets of uncertainties and their differences.
    """
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    rows = []
    for observation_id, row_index in matched_rows.items():
        covariance = np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))
        cos_dec = np.cos(observation_dataset.observation_value(observation_id)[1])
        record = table.loc[row_index]
        rows.append({
            "observation_id": observation_id,
            "station": record["station"],
            "sigma_ra": np.sqrt(covariance[0, 0]) * cos_dec * ARCSEC_PER_RADIAN,
            "sigma_ra_post": record["sigma_ra_post"],
            "sigma_dec": np.sqrt(covariance[1, 1]) * ARCSEC_PER_RADIAN,
            "sigma_dec_post": record["sigma_dec_post"],
            "correlation": covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]),
            "correlation_post": record["correlation_post"],
        })
    comparison = pd.DataFrame(rows)
    comparison["ra_relative_difference"] = comparison["sigma_ra"] / comparison["sigma_ra_post"] - 1.0
    comparison["dec_relative_difference"] = comparison["sigma_dec"] / comparison["sigma_dec_post"] - 1.0
    comparison["correlation_difference"] = comparison["correlation"] - comparison["correlation_post"]
    largest = {column: comparison[column].abs().max()
               for column in ("ra_relative_difference", "dec_relative_difference", "correlation_difference")}
    print(f"Weights against the Aegis post-fit uncertainties ({len(comparison)} observations): largest relative "
          f"difference {largest['ra_relative_difference']:.2e} (RA*cos(Dec)), {largest['dec_relative_difference']:.2e} "
          f"(Dec); largest correlation difference {largest['correlation_difference']:.2e}.", flush=True)

    different = ((comparison["ra_relative_difference"].abs() > POST_FIT_SIGMA_TOLERANCE)
                 | (comparison["dec_relative_difference"].abs() > POST_FIT_SIGMA_TOLERANCE)
                 | (comparison["correlation_difference"].abs() > POST_FIT_CORRELATION_TOLERANCE))
    if different.any():
        raise ValueError(
            f"{int(different.sum())} of {len(comparison)} weights differ from the Aegis post-fit uncertainties:\n"
            + comparison.loc[different].to_string(float_format=lambda value: f"{value:.5f}"))
    return comparison


def check_weights_table(table, path):
    """Check that a table of NEOCC weights is not empty and has valid uncertainties and correlations."""
    if table.empty:
        raise ValueError(f"{path} contains no observations.")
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


def get_dataset_data(observation_dataset, condition, fields, ordering="internal"):
    """Data of the selected observations of a dataset (ObservationDataset.get_data), as a dict keyed by field name.

    fields are the names of ObservationDataField values (e.g. "times", "observation_ids", "metadata").
    """
    data_fields = [getattr(observations.ObservationDataField, field) for field in fields]
    data = observation_dataset.get_data(condition, fields=data_fields, ordering=ordering)
    return {field: data[data_field] for field, data_field in zip(fields, data_fields)}


def observation_epochs_and_stations(observation_dataset):
    """Return the observation ids, epochs (as stored) and receiving stations of the active observations."""
    data = get_dataset_data(
        observation_dataset,
        observations.observation_query.active,
        fields=("times", "observation_ids", "set_ids", "metadata"),
        ordering="estimation",
    )
    stations = {
        set_id: metadata["link_definition"].link_ends[observable_models_setup.links.receiver].reference_point
        for set_id, metadata in data["metadata"].items()
    }
    return list(data["observation_ids"]), list(data["times"]), [stations[set_id] for set_id in data["set_ids"]]


def match_observations(observation_dataset, table, source):
    """Return a one-to-one mapping of observation id to table row, failing on anything that does not match."""
    observation_ids, times, stations = observation_epochs_and_stations(observation_dataset)
    if len(observation_ids) != len(table):
        raise ValueError(f"The dataset has {len(observation_ids)} observations, but {source} has {len(table)}.")
    matched_rows = {}
    for observation_id, time, station in zip(observation_ids, times, stations):
        candidates = table.loc[table["station"] == station]
        if candidates.empty:
            raise ValueError(f"{source} has no observations of station {station}.")
        row_index = (candidates["tdb_seconds"] - float(time)).abs().idxmin()
        row = table.loc[row_index]
        ra, dec = observation_dataset.observation_value(observation_id)
        time_difference = abs(row["tdb_seconds"] - float(time))
        ra_difference = abs(np.angle(np.exp(1j * (row["ra"] - ra)))) * np.cos(dec) * ARCSEC_PER_RADIAN
        dec_difference = abs(row["dec"] - dec) * ARCSEC_PER_RADIAN
        if (time_difference > MATCH_TIME_TOLERANCE or ra_difference > MATCH_ANGLE_TOLERANCE
                or dec_difference > MATCH_ANGLE_TOLERANCE):
            raise ValueError(
                f"Observation {observation_id} of station {station} does not match {source}: {time_difference:.3f} s, "
                f'RA {ra_difference:.3f}", Dec {dec_difference:.3f}".')
        if row_index in matched_rows.values():
            raise ValueError(f"Two observations of station {station} match the same {source} record.")
        matched_rows[observation_id] = row_index
    return matched_rows, dict(zip(observation_ids, zip(times, stations)))


def apply_solution_weights(solution, observation_dataset):
    """Apply the weights and the rejections of a solution to an observation dataset.

    For "neocc_published", the weights of its residual file are set in the dataset. For "neocc_unpublished", the weights
    were built by tudat when the dataset was created (load_neocc_unpublished_astrometry), and are checked against the
    post-fit uncertainties of Aegis. Returns the table of the NEOCC records and the mapping of observation id to table row
    (None for "jpl_published", whose VFCC17 weights are already set when the tracking data is loaded).
    """
    check_solution(solution)
    weights = SOLUTIONS[solution]["weights"]
    if weights == "vfcc17":
        return None, None
    if weights == "neocc_published":
        table, source = read_neocc_published_rwo(), "the NEOCC published solution"
    else:
        table, source = read_neocc_unpublished_rwo_xml(), "the NEOCC solution with time uncertainties"
    matched_rows, epochs_and_stations = match_observations(observation_dataset, table, source)

    if weights == "neocc_unpublished":
        # The weights built by tudat must be the ones that Aegis used in its fit
        check_aegis_post_fit_weights(observation_dataset, table, matched_rows)
    else:
        expected_covariances = {}
        for observation_id, row_index in matched_rows.items():
            row = table.loc[row_index]
            declination = observation_dataset.observation_value(observation_id)[1]
            sigma_ra, sigma_dec = row["sigma_ra"] / ARCSEC_PER_RADIAN, row["sigma_dec"] / ARCSEC_PER_RADIAN
            observation_dataset.set_weight_block(
                [observation_id], [observation_id],
                angular_weight_block(declination, sigma_ra, sigma_dec, row["correlation"]),
            )
            expected_covariances[observation_id] = angular_covariance_block(
                declination, sigma_ra, sigma_dec, row["correlation"])
        # The stored weights must return the covariances that they were built from
        vector_data = observation_dataset.observation_vector_data(include_rejected=True)
        for observation_id, expected_covariance in expected_covariances.items():
            covariance = np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))
            if not np.allclose(covariance, expected_covariance, rtol=1.0e-8, atol=0.0):
                raise RuntimeError(f"The stored weight of observation {observation_id} does not match its covariance.")

    # Observations rejected by NEOCC: each is selected by its (exact) epoch, and the selection is checked to contain
    # only that observation
    rejected = [(observation_id, *epochs_and_stations[observation_id]) for observation_id, row_index
                in matched_rows.items() if not table.loc[row_index, "selected"]]
    for observation_id, time, station in rejected:
        number_rejected = len(observation_dataset.get_observation_ids(observations.observation_query.rejected))
        observation_dataset.reject_observations(
            observations.observation_query.time == time, reason=f"Rejected in {source}")
        if len(observation_dataset.get_observation_ids(observations.observation_query.rejected)) != number_rejected + 1:
            raise RuntimeError(f"Rejecting the NEOCC outlier {observation_id} ({station}) did not reject exactly one "
                               "observation.")
    print(f"{'Checked' if weights == 'neocc_unpublished' else 'Applied'} the weights of {source} for "
          f"{len(matched_rows)} observations; rejected as in NEOCC: "
          f"{[station for _, _, station in rejected]}.", flush=True)
    return table, matched_rows


#####################################################################
#################   SETTINGS   ######################################
#####################################################################

# Orbit solution to compute, from both the MPC 80-column and the ADES astrometry (see the definitions above):
# "jpl_published" (no C40, VFCC17 weights by tudat, no time uncertainties), "neocc_published" (all observations, weights
# and rejections of the NEOCC published solution, no time uncertainties) or "neocc_unpublished" (all observations,
# NEOCC weights with time uncertainties)
SOLUTION = "neocc_unpublished"
check_solution(SOLUTION)
DATASET_LABEL = f"MPC astrometry, {SOLUTIONS[SOLUTION]['label']}" # completed in main with the data format
FORMAT_NAMES = {"OBS80": "80-column times", "ADES": "ADES times"}
# Compare each solution with the Aegis orbit (and its residuals, for "neocc_unpublished"), and save it at its epoch
COMPARE_WITH_AEGIS = True
AEGIS_ORBIT_PATH = Path(__file__).with_name("2023VD3.orb")
GAUSS_GRAVITATIONAL_CONSTANT = 0.01720209895 # [au^(3/2)/day] defines the Aegis elements
AEGIS_ELEMENT_NAMES = ("a [au]", "e sin(LP)", "e cos(LP)", "tan(i/2) sin(LN)", "tan(i/2) cos(LN)", "mean long. [deg]")
CLOSE_APPROACH_UTC = pd.Timestamp("2023-11-08T17:43:00") # Earth close approach, marked in the residual figures

# Light-time geometry uses barycentric positions at emission and reception.
GLOBAL_FRAME_ORIGIN = "SSB"
PROPAGATION_CENTRAL_BODY = "Sun"
HORIZONS_ORIGIN = "500@10"
FRAME_ORIENTATION = "J2000"

# Source of the target's reference trajectory (initial ephemeris and orbit-difference plots):
# "bsp" reads the SPK file of the target, "horizons" queries JPL Horizons
REFERENCE_EPHEMERIS_SOURCE = "bsp"
TARGET_SPICE_ID = "54402984"
TARGET_BSP_PATH = Path(__file__).with_name(f"{TARGET_SPICE_ID}.bsp")
TARGET_BSP_EPHEMERIS_STEP = 3600.0 # [s] step in sampling the target BSP, as REFERENCE_EPHEMERIS_STEP for Horizons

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
# The data format (OBS80 or ADES) is appended to the stem of this name by export_orbit_solution
ORBIT_SOLUTION_PATH = Path(__file__).with_name(orbit_solution_file_name(TARGET, SOLUTION, ""))
ELEMENT_NAMES = ("a", "e", "i", "w", "om", "ma")

# Line of variations (LOV): LOV_STEPS_PER_SIDE solutions on each side of the nominal, LOV_STEP_SIZE_IN_SIGMA standard
# deviations apart, so that 2 * LOV_STEPS_PER_SIDE + 1 solutions (nominal included) cover +-LOV_STEPS_PER_SIDE *
# LOV_STEP_SIZE_IN_SIGMA sigma. The LOV is sampled for the datasets in LOV_DATASETS ("OBS80" and/or "ADES").
LOV_DATASETS = ("OBS80","ADES")
COMPUTE_LOV = True # False only estimates (and saves) the nominal solutions
LOV_STEPS_PER_SIDE = 10
LOV_STEP_SIZE_IN_SIGMA = 0.3
LOV_MAXIMUM_ITERATIONS = 5 # iterations of each constrained differential correction
# Scaling of the state used to define the weak direction: positions in au, velocities in au/day
LOV_LENGTH_SCALE = constants.ASTRONOMICAL_UNIT # [m]
LOV_TIME_SCALE = constants.JULIAN_DAY # [s]
# One folder per dataset (the dataset name is appended), with one JSON file per LOV solution, read by the target plane script
LOV_SOLUTIONS_FOLDER = Path(__file__).with_name(lov_solutions_folder_name(TARGET, SOLUTION, ""))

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
    if REFERENCE_EPHEMERIS_SOURCE == "bsp":
        # The estimator requires a tabulated ephemeris for the propagated body, so the BSP is sampled
        body_settings.get(TARGET).ephemeris_settings = environment_setup.ephemeris.interpolated_spice(
            float(first_epoch), float(final_epoch), TARGET_BSP_EPHEMERIS_STEP, PROPAGATION_CENTRAL_BODY,
            FRAME_ORIENTATION, interpolators.lagrange_interpolation(8), TARGET_SPICE_ID)
    else:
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

    For the solution with time uncertainties, tudat adds the time uncertainties to the weights when the observation
    dataset is created, along the rates of right ascension and declination of the reference trajectory of the target
    installed in the environment (create_bodies), so that a single estimation is needed.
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

    # Weights and rejections of the NEOCC solutions (the VFCC17 weights of "jpl_published" are set when loading)
    post_fit, matched_rows = apply_solution_weights(SOLUTION, observation_dataset)
    if SOLUTIONS[SOLUTION]["outlier_rejection"]:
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
    observation_dataset.delete_rejected_observations()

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
        # For the NEOCC solutions, the selection of NEOCC is kept: no outlier rejection during the fit
        outlier_rejection_settings=estimation_analysis.carpino_outlier_rejection_settings(
            chi2_rejection_threshold=9.0,
            chi2_recovery_threshold=4.0,
            maximum_rejected_fraction=1.0,
            first_iteration_with_rejection=1,
        ) if SOLUTIONS[SOLUTION]["outlier_rejection"] else None,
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
    return (output, observation_dataset, estimator, parameters_to_estimate, bodies, propagator_settings, post_fit,
            matched_rows)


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
    data = get_dataset_data(
        observation_dataset,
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


def reference_states_at(epochs):
    """Return the heliocentric reference states used for the orbit comparisons."""
    if REFERENCE_EPHEMERIS_SOURCE == "bsp":
        return np.array([
            spice.get_body_cartesian_state_at_epoch(TARGET_SPICE_ID, "Sun", FRAME_ORIENTATION, "NONE", epoch)
            for epoch in epochs
        ])
    return horizons_states_at(epochs)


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


def plot_results(output, estimator, residuals, track_residuals):
    """Plot the integration time steps, the residual table, the residuals along and across the sky motion, and the
    R/S/W orbit difference with respect to Horizons."""
    print("Creating time-step and residual figures...", flush=True)
    plot_time_steps(output)
    plot_residuals(residuals)
    plot_track_residuals_versus_rate(track_residuals)
    epochs = orbit_comparison_epochs(output)
    differences, sigmas = orbit_difference_rsw(output, estimator, epochs, reference_states_at(epochs))
    plot_orbit_difference(epoch_to_year(epochs), differences, sigmas)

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
    data = get_dataset_data(
        observation_dataset,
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
        exact_table, in_degrees=False, vfcc17_weights=True, add_star_catalog_corrections=True)
    mpc_time_tracking_data, _ = read_astropy_optical_data(
        mpc_time_table, in_degrees=False, vfcc17_weights=True, add_star_catalog_corrections=True)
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
    horizons_state = reference_states_at([epoch])[0]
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
        # Formal covariance of the heliocentric J2000 (equatorial) Cartesian state above, at the same epoch [m, m/s]
        "covariance_heliocentric_state_j2000": np.asarray(propagated_covariance)[:6, :6].tolist(),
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
        if point["index"] == 0:
            # Nominal solution: the covariance is also propagated to the epoch of the files, to be mapped on the
            # target plane together with the LOV (variational equations, so only for this solution)
            heliocentric_state, propagated_covariance = propagate_to_epoch(
                bodies, point["state"], estimation_epoch, epoch, initial_covariance=np.asarray(point["covariance"]))
        else:
            heliocentric_state = propagate_to_epoch(bodies, point["state"], estimation_epoch, epoch)
            propagated_covariance = None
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
        if propagated_covariance is not None:
            # Formal covariance of the heliocentric J2000 (equatorial) Cartesian state, at the epoch of the file [m, m/s]
            solution["covariance_heliocentric_state_j2000"] = np.asarray(propagated_covariance)[:6, :6].tolist()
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


def observation_stations(observation_dataset):
    """Return the observation ids and epochs of the active observations, and their receiving stations."""
    data = get_dataset_data(
        observation_dataset,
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


def compare_with_aegis(output, residuals, observation_dataset, post_fit, matched_rows):
    """Compare the on-sky residuals and the chi of every observation with the Aegis values.

    The chi of an observation is normalised with the covariance of its post-fit residual, C - A P A^T, with C the
    covariance of the observation, A its partials with respect to the estimated parameters and P their covariance, as
    in OrbFit and Aegis: the residual of an observation that constrains the orbit strongly is smaller than its
    uncertainty. The chi of the Aegis residuals is computed in the same way (Aegis reports its own chi in localUse,
    which is not part of the ADES standard).
    """
    vector_data = observation_dataset.observation_vector_data(include_rejected=True)
    design_matrix = np.asarray(output.design_matrix)
    parameter_covariance = np.asarray(output.covariance)
    rows = []
    for observation_id, panel in residuals.groupby("observation_id", sort=False):
        row = post_fit.loc[matched_rows[observation_id]]
        residual = panel.sort_values("component")["residual"].to_numpy()
        partials = design_matrix[[vector_data.vector_row(observation_id, component) for component in (0, 1)]]
        residual_covariance = (np.asarray(vector_data.inverse_weight_matrix_for_observation(observation_id))
                               - partials @ parameter_covariance @ partials.T)
        cos_dec = np.cos(observation_dataset.observation_value(observation_id)[1])
        aegis_residual = np.array([row["res_ra"] / cos_dec, row["res_dec"]]) / ARCSEC_PER_RADIAN
        rows.append({
            "station": row["station"],
            "res_ra": residual[0] * cos_dec * ARCSEC_PER_RADIAN,
            "res_dec": residual[1] * ARCSEC_PER_RADIAN,
            "aegis_res_ra": row["res_ra"],
            "aegis_res_dec": row["res_dec"],
            "chi": np.sqrt(residual @ np.linalg.solve(residual_covariance, residual)),
            "aegis_chi": np.sqrt(aegis_residual @ np.linalg.solve(residual_covariance, aegis_residual)),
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


def export_orbit_solution_at_aegis_epoch(output, estimator, aegis, appendix_str=""):
    """Save the estimated orbit, and its formal covariance, at the Aegis epoch."""
    epoch = aegis["epoch"]
    heliocentric_state = state_at_epoch(output, epoch)
    propagated_covariance = np.asarray(estimation_analysis.propagate_covariance(
        output.covariance, estimator.state_transition_interface, [epoch],
    )[epoch])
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
        # Formal covariance of the heliocentric J2000 (equatorial) Cartesian state above, at the same epoch [m, m/s]
        "covariance_heliocentric_state_j2000": np.asarray(propagated_covariance)[:6, :6].tolist(),
    }
    orbit_solution_path = Path(__file__).with_name(
        orbit_solution_file_name(TARGET, SOLUTION, appendix_str, "_aegis_epoch"))
    orbit_solution_path.write_text(json.dumps(solution, indent=2))
    print(f"Saved the orbit solution to {orbit_solution_path}")


def main():
    """Estimate the selected orbit solution with both data formats, compare it with JPL (and Aegis), save it, and
    sample its line of variations."""
    global DATASET_LABEL
    print(f"Starting estimation of {TARGET}: {SOLUTIONS[SOLUTION]['label']}", flush=True)
    spice.load_standard_kernels()
    for kernel in SB441_N16_KERNELS:
        spice.load_kernel(str(Path(get_spice_kernel_path()) / kernel))
    if REFERENCE_EPHEMERIS_SOURCE == "bsp":
        spice.load_kernel(str(TARGET_BSP_PATH))
    elif REFERENCE_EPHEMERIS_SOURCE != "horizons":
        raise ValueError(f"REFERENCE_EPHEMERIS_SOURCE must be 'bsp' or 'horizons', not {REFERENCE_EPHEMERIS_SOURCE!r}")
    # The estimated orbit is saved at the epoch of the JPL orbit solution (and at the one of the Aegis orbit)
    jpl_solution = jpl_orbit_solution()
    aegis_orbit = load_aegis_orbit(AEGIS_ORBIT_PATH) if COMPARE_WITH_AEGIS else None

    residuals_per_format = {}
    for data_format in DATA_FORMATS:
        DATASET_LABEL = f"MPC astrometry, {SOLUTIONS[SOLUTION]['label']}, {FORMAT_NAMES[data_format]}"
        print(f"\nRunning estimation for: {DATASET_LABEL}...", flush=True)
        tracking_data, observation_start_epoch, observation_end_epoch = load_astrometry(SOLUTION, data_format, TARGET)
        (output, dataset, estimator, parameters_to_estimate, bodies, propagator_settings, post_fit,
         matched_rows) = perform_estimation(
            tracking_data, observation_start_epoch, observation_end_epoch, jpl_solution["epoch"],
        )
        # Estimation epoch, as set in perform_estimation
        estimation_epoch = 0.5 * (observation_start_epoch + observation_end_epoch)
        residuals = residual_table(output, dataset)
        print_residual_summary(residuals)
        residuals_per_format[data_format] = residuals

        if COMPARE_WITH_AEGIS:
            # The residuals of Aegis are those of the NEOCC solution with time uncertainties
            if SOLUTION == "neocc_unpublished":
                compare_with_aegis(output, residuals, dataset, post_fit, matched_rows)
            compare_orbit_with_aegis(output, estimator, aegis_orbit)
            export_orbit_solution_at_aegis_epoch(output, estimator, aegis_orbit, appendix_str=data_format)
        export_orbit_solution(output, estimator, jpl_solution, ORBIT_SOLUTION_PATH, appendix_str=data_format,
                              bodies=bodies, estimation_epoch=estimation_epoch)

        if COMPUTE_LOV and data_format in LOV_DATASETS:
            print(f"\nLine of variations for: {DATASET_LABEL}", flush=True)
            lov_points = sample_lov(output, dataset, estimator, parameters_to_estimate)
            export_lov_solutions(lov_points, bodies, propagator_settings, estimation_epoch, jpl_solution, data_format)
            plot_lov(lov_points, data_format)

        sky_rates = compute_sky_rates(dataset)
        along_track, cross_track = compute_along_cross_track_directions(sky_rates)
        track_residuals = project_residuals_on_track(residuals, sky_rates, along_track, cross_track)
        plot_results(output, estimator, residuals, track_residuals)

    DATASET_LABEL = f"MPC astrometry, {SOLUTIONS[SOLUTION]['label']}"
    plot_residuals_difference_ades_non_ades(residuals_per_format["OBS80"], residuals_per_format["ADES"])
    prefit_mpc_time, prefit_ades_time = compute_prefit_time_difference_residuals()
    plot_residuals_difference_ades_non_ades(
        prefit_mpc_time, prefit_ades_time,
        title=f"{DATASET_LABEL}: prefit residuals on the Horizons trajectory, with the same angles",
        labels=("MPC 80-column time", "ADES time"),
    )
    # Figures of both formats, shown together (or saved to one PDF)
    show_or_save_figures()


if __name__ == "__main__":
    # Keep Python progress visible in terminals, IDE consoles and redirected logs.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    main()
