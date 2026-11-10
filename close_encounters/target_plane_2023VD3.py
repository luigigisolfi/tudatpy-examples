"""
# Target plane (B-plane) of asteroid close encounters with the Earth

## Objectives
This example shows how to compute the **target plane** (also called **B-plane**) traces of an asteroid during its
close approaches to the Earth, and how to compare them with the close approach data of the
[JPL Small-Body Database](https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html) (SBDB).

The initial orbit of the asteroid (osculating elements and non-gravitational parameters) is taken either from the
JPL orbit solution in the SBDB, or from the orbits estimated with tudat from observations (see
`2023_vd3_estimation_no_time_weights.py` and `2023_vd3_estimation_time_weights.py`). It is propagated with a high fidelity dynamical model through a given time window, and
the close approaches to the Earth are found from the propagated orbit. For each of them, the procedure is:

1. Take the geocentric state of the asteroid at the closest approach.
2. Compute the velocity at infinity, $v_\\infty = \\sqrt{\\mu / -a}$, with $\\mu$ the gravitational parameter of the Earth
   and $a < 0$ the semi-major axis of the (hyperbolic) geocentric orbit.
3. Compute $\\hat{S}$, the direction of $\\vec{v}_\\infty$ (incoming asymptote).
4. Pick a reference vector $\\hat{V}$, here the $-z$ axis of the ICRF (equatorial) frame.
5. Compute $\\hat{T} = (\\hat{V} \\times \\hat{S}) / |\\hat{V} \\times \\hat{S}|$.
6. Compute $\\hat{R}$, which completes the right-handed triad $(\\hat{S}, \\hat{T}, \\hat{R})$.
7. Compute the impact parameter $B = h / v_\\infty$, with $h$ the norm of the geocentric angular momentum $\\vec{h}$.
8. Compute the projections of $\\vec{B}$ onto $\\hat{T}$ and $\\hat{R}$:
   $B_T = -\\hat{R} \\cdot \\vec{h} / v_\\infty$ and $B_R = \\hat{T} \\cdot \\vec{h} / v_\\infty$.
9. Compare the result with two JPL references: the trace obtained from the SBDB close approach data alone, and the
   trace computed (with the same steps 2 to 8) from the geocentric state given by JPL Horizons.

When the tudat propagation starts from the JPL orbit solution, the comparison tests the propagation and the B-plane
computation only. When it starts from the tudat orbit solution, it shows a close approach analysis entirely within
tudat, from the observations to the B-plane trace, and the comparison also includes the difference between the
tudat and JPL orbit solutions.

The script can process several orbit solutions in one run: the solutions listed in `SOLUTIONS_LIST` are each
propagated and processed in the same way, and their B-plane traces are compared with the JPL traces and plotted on
the same B-plane. Each solution has its own close approach, so its B-plane is computed at its own closest approach
epoch; all traces are then projected on the axes of the JPL B-plane, which is the common frame of the comparison.

The propagation includes all relevant perturbations, but steps 2 to 8 describe the encounter with the
**osculating geocentric hyperbola**, i.e. the two-body orbit around the Earth that matches the propagated state at
the closest approach. This approximation is accurate when, at the closest approach, the motion of the asteroid
is dominated by the Earth's gravity. This is also the definition of the B-plane used for asteroid impact
monitoring (the so-called modified target plane).

As target asteroid we use 2023 VD3, which passed at about 490 000 km from the centre of the Earth on 8 November 2023,
and whose next close approach to the Earth is on 9 November 2034. The time window of the close approaches is set
in the configuration below.
"""

"""
## Import statements
Besides the usual tudatpy modules, we use the tudatpy `SBDBquery` interface to retrieve the orbit, the Yarkovsky
parameter and the close approaches of the asteroid from the JPL SBDB, and the tudatpy `HorizonsQuery` interface to
retrieve its geocentric state at the close approaches from JPL Horizons.
"""


# Standard modules
import os
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
# JPL SBDB and Horizons queries
from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.horizons import HorizonsQuery

# Tudat modules
from tudatpy import constants
from tudatpy.interface import spice
from tudatpy.data import get_spice_kernel_path
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup, simulator
from tudatpy.estimation import estimation_analysis
from tudatpy.astro import close_encounters, element_conversion, time_representation
from tudatpy.astro.time_representation import DateTime
from tudatpy.math import interpolators
from tudatpy.util import result2array
from scipy.optimize import minimize_scalar

"""
## Configuration
We load the standard SPICE kernels, which provide the ephemerides of the planets, and two additional kernels, so
that the perturbing asteroids are modelled as in the JPL orbit solution:
* `sb441-n16.bsp`: the ephemerides of the 16 most massive main belt asteroids (SB441-N16), integrated by JPL
  consistently with the DE441 planetary ephemerides. It replaces the older asteroid ephemerides of the standard
  kernels. It can be downloaded from https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/
* `gm_de440.tpc`: the gravitational parameters used by JPL Horizons, including the DE440 values for the planets and
  the SB441-N16 values for the 16 asteroids. It can be downloaded from
  https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/

Both are expected in the tudat SPICE kernel folder. Since they are loaded after the standard kernels, their data take
precedence over the standard ones.

We then define the main inputs: the number of the asteroid, the target body, and the time window in which the close
approaches are considered, both for the SBDB and for tudat.
"""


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

# Orbit solutions whose close approaches are computed and plotted on the same B-plane, as (solution, data format,
# epoch) entries. The solutions are those of orbit_solution_settings.py: "jpl_published", "neocc_published" or
# "neocc_unpublished"; the data format is "OBS80" or "ADES"; the epoch is "jpl" for the files written (at the epoch of
# the JPL orbit solution) by 2023_vd3_estimation_no_time_weights.py, or "aegis" for those written (at the epoch of the
# Aegis orbit) by 2023_vd3_estimation_time_weights.py. The entry "jpl" (instead of a tuple) adds the JPL orbit solution
# from the SBDB, propagated by tudat.
SOLUTIONS_TO_PLOT = [
    ("jpl_published", "ADES", "jpl"),
    ("jpl_published", "OBS80", "jpl"),
    ("neocc_published", "ADES", "jpl"),
    ("neocc_published", "OBS80", "jpl"),
    ("neocc_unpublished", "ADES", "jpl"),
    ("neocc_unpublished", "OBS80", "jpl")
]
SOLUTION_NAMES = {
    "jpl_published": "JPL published (no C40, VFCC17)",
    "neocc_published": "NEOCC published",
    "neocc_unpublished": "NEOCC unpublished (time unc.)",
}


def orbit_solution_file_name(solution, data_format, epoch):
    """Name of the JSON file of an orbit solution, as written by the estimation scripts (orbit_solution_settings.py)."""
    suffix = {"jpl": "", "aegis": "_aegis_epoch"}[epoch]
    return f"tudat_orbit_solution_{asteroid_name}_{solution}_{data_format}{suffix}.json"


# File names (or "jpl") of the solutions, and their labels in the printouts and plots
SOLUTIONS_LIST = [entry if entry == "jpl" else orbit_solution_file_name(*entry) for entry in SOLUTIONS_TO_PLOT]
SOLUTION_LABELS = {"jpl": "JPL orbit solution (SBDB), propagated by tudat"}
SOLUTION_LABELS.update({
    orbit_solution_file_name(*entry): f"{SOLUTION_NAMES[entry[0]]}, {entry[1]}"
                                      + (" (Aegis epoch)" if entry[2] == "aegis" else "")
    for entry in SOLUTIONS_TO_PLOT if entry != "jpl"
})
# Folder of this example: the folder of the script, or the working folder when running the notebook
example_folder = Path(__file__).parent if "__file__" in globals() else Path.cwd()

# B-plane coordinates: (B_T, B_R), with the default reference vector of compute_b_plane_coordinates (the -z axis of
# the ICRF). The Öpik coordinates (xi, zeta) are computed separately with compute_opik_coordinates.


"""
## Retrieve the orbit, the Yarkovsky parameter and the close approaches from the JPL SBDB
The SBDB provides the JPL orbit solution of the asteroid as heliocentric osculating elements, referred to the J2000
ecliptic, at a given epoch in TDB, with full precision.

For each close approach to the target body in the time window, the SBDB provides (among others) the epoch of the
closest approach (`epoch`, in seconds since J2000 TDB), the nominal closest approach distance (`dist`, in m) and the
velocity at infinity (`v_inf`, in m/s), all computed by JPL from its own orbit solution. The `SBDBquery` interface
converts them from the SBDB units to the tudat conventions. These quantities are **not** used by tudat:
they are only used to build the SBDB-only traces, and to compare them with the tudat ones.

The Yarkovsky effect is a small, but secular, along-track acceleration due to the anisotropic thermal emission of
the asteroid. When it can be measured from the observations, the JPL orbit solution provides it as the transverse
non-gravitational parameter $A_2$, and it can also include a radial non-gravitational parameter $A_1$.
Non-gravitational parameters that are not estimated for an asteroid are set to zero. Following the JPL model, both
act with the same dependence on the heliocentric distance $r$:

$$\\mathbf{a}_{NG} = \\left(\\frac{1\\,\\text{au}}{r}\\right)^2 \\left(A_1 \\hat{\\mathbf{r}} + A_2 \\hat{\\mathbf{t}}\\right)$$

where $\\hat{\\mathbf{r}}$ is the radial (anti-Sun) direction and $\\hat{\\mathbf{t}}$ the transverse direction.

The orbital elements, $A_1$ and $A_2$ are the only SBDB quantities used by tudat.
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

sbdb_orbit = sbdb_query["orbit"]
sbdb_elements = sbdb_orbit["elements"]

sbdb_orbit_solution_epoch = time_representation.julian_day_to_seconds_since_epoch(float(sbdb_orbit["epoch"].value))
print(f"\nJPL orbit solution {sbdb_orbit['orbit_id']} of {asteroid_name} at epoch "
      f"{DateTime.from_epoch(sbdb_orbit_solution_epoch).to_iso_string()[:10]} TDB:")

# a,e,i, RAAN, omega, mean_anomaly
for key in ["a", "e", "i", "om", "w", "ma"]:
    print(f"  {key:>3}: {sbdb_elements[key]}")

# Non-gravitational parameters [A1, A2, A3] in m/s^2 (zero when not estimated)
non_gravitational_parameters = sbdb_query.nongrav_params
radial_non_gravitational_parameter = non_gravitational_parameters[0]
yarkovsky_parameter = non_gravitational_parameters[1]

print(f"\nRadial non-gravitational parameter A1 from JPL SBDB: {radial_non_gravitational_parameter:.4e} m/s^2")
print(f"Yarkovsky parameter A2 from JPL SBDB:                {yarkovsky_parameter:.4e} m/s^2")



"""
## Initial orbit of each solution
Each initial orbit is defined by heliocentric osculating elements referred to the J2000 ecliptic (semi-major axis,
eccentricity, inclination, argument of periapsis, longitude of the ascending node and mean anomaly, in SI units and
radians), at a given epoch in TDB, together with the non-gravitational parameters $A_1$ and $A_2$.

* For the entry `"jpl"`, these are the JPL orbit solution and its non-gravitational parameters.
* For a JSON file, they are read from the file, written by one of the estimation scripts at the epoch of its own
  reference solution (e.g. the JPL or the Aegis orbit solution epoch: the epochs can differ between files). The file
  also contains the gravitational parameter of the Sun used to compute the elements, which we use to convert them
  back. Non-gravitational parameters that are not estimated are zero.
"""


def read_initial_orbit(entry):
    """Label, epoch, elements, Sun gravitational parameter (None: the one of the environment), A1 and A2 of an entry."""
    label = SOLUTION_LABELS.get(entry, Path(entry).stem)
    if entry == "jpl":
        return {
            "label": label,
            "epoch": sbdb_orbit_solution_epoch,
            "elements": np.array([
                float(sbdb_elements["a"].value) * constants.ASTRONOMICAL_UNIT,
                float(sbdb_elements["e"]),
                np.deg2rad(float(sbdb_elements["i"].value)),
                np.deg2rad(float(sbdb_elements["w"].value)),
                np.deg2rad(float(sbdb_elements["om"].value)),
                np.deg2rad(float(sbdb_elements["ma"].value)),
            ]),
            "sun_gravitational_parameter": None,
            "A1": radial_non_gravitational_parameter,
            "A2": yarkovsky_parameter,
            # The covariance of the JPL orbit solution is not used here
            "covariance": None,
        }
    solution = json.loads((example_folder / entry).read_text())
    elements = solution["elements"]
    return {
        "label": label,
        "epoch": solution["epoch_tdb_seconds_since_j2000"],
        "elements": np.array([
            elements["semi_major_axis"],
            elements["eccentricity"],
            elements["inclination"],
            elements["argument_of_periapsis"],
            elements["longitude_of_ascending_node"],
            elements["mean_anomaly"],
        ]),
        "sun_gravitational_parameter": solution["sun_gravitational_parameter"],
        "A1": solution["A1"],
        "A2": solution["A2"],
        # Formal covariance of the heliocentric J2000 Cartesian state at the epoch of the file, written by the
        # estimation scripts (None for files written before it was added)
        "covariance": (np.asarray(solution["covariance_heliocentric_state_j2000"])
                       if "covariance_heliocentric_state_j2000" in solution else None),
    }


initial_orbits = [read_initial_orbit(entry) for entry in SOLUTIONS_LIST]
for initial_orbit in initial_orbits:
    print(f"\nInitial orbit ({initial_orbit['label']}) at "
          f"{DateTime.from_epoch(initial_orbit['epoch']).to_iso_string()[:19]} TDB:")
    print(f"  a = {initial_orbit['elements'][0] / constants.ASTRONOMICAL_UNIT:.16f} au, "
          f"e = {initial_orbit['elements'][1]:.16f}")
    for name, value in zip(["i", "w", "om", "ma"], initial_orbit["elements"][2:]):
        print(f"  {name:>2} = {np.rad2deg(value):.13f} deg")
    print(f"  A1 = {initial_orbit['A1']:.4e} m/s^2, A2 = {initial_orbit['A2']:.4e} m/s^2")
    if initial_orbit["covariance"] is not None:
        position_sigma = np.sqrt(np.trace(initial_orbit["covariance"][:3, :3]))
        print(f"  Covariance available (1-sigma position {position_sigma / 1e3:.3f} km): mapped on the B-plane")
    else:
        print("  No covariance available: only the trace is plotted")


"""
## Environment setup
The environment contains the Sun, all planets, the Moon, and the 16 most massive main belt asteroids
(the same set used by JPL for asteroid orbit determination). The ephemerides and gravitational parameters of the
asteroids are read from the SB441-N16 and `gm_de440.tpc` kernels loaded above, using their SPICE IDs
(2000000 + asteroid number).

Mars, Jupiter, Saturn, Uranus and Neptune are represented by the barycentres of their systems (planet and moons),
with the gravitational parameter of the whole system, as in the JPL dynamical model. 
The Earth is created with its default spherical harmonic gravity field and rotation model, so that the dynamical
model can include the Earth's oblateness during the encounter.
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
## Initial state
The initial elements of each solution are converted to a Cartesian state with the gravitational parameter of the Sun,
and then rotated from the J2000 ecliptic frame (`ECLIPJ2000`) to the J2000 equatorial frame, which is our global frame
orientation.
"""


sun_gravitational_parameter = bodies.get("Sun").gravitational_parameter


def initial_state_of_orbit(initial_orbit):
    """Heliocentric J2000 (equatorial) Cartesian state of an initial orbit, at its epoch."""
    elements = initial_orbit["elements"]
    elements_sun_gravitational_parameter = initial_orbit["sun_gravitational_parameter"]
    if elements_sun_gravitational_parameter is None:
        elements_sun_gravitational_parameter = sun_gravitational_parameter
    eccentricity = elements[1]
    initial_state_ecliptic = element_conversion.keplerian_to_cartesian_elementwise(
        gravitational_parameter=elements_sun_gravitational_parameter,
        semi_major_axis=elements[0],
        eccentricity=eccentricity,
        inclination=elements[2],
        argument_of_periapsis=elements[3],
        longitude_of_ascending_node=elements[4],
        true_anomaly=element_conversion.mean_to_true_anomaly(eccentricity, elements[5]),
    )
    ecliptic_to_equatorial = spice.compute_rotation_matrix_between_frames(
        "ECLIPJ2000", global_frame_orientation, initial_orbit["epoch"]
    )
    return np.concatenate(
        [ecliptic_to_equatorial @ initial_state_ecliptic[:3], ecliptic_to_equatorial @ initial_state_ecliptic[3:]]
    )



"""
## Dynamical model
The asteroid is treated as a massless body, subject to:
* the point mass gravity of the Sun, all planets, the Moon, and the 16 most massive main belt asteroids,
* the Schwarzschild relativistic correction of the Sun,
* the spherical harmonic gravity field of the Earth, up to degree and order 8,
* the Yarkovsky acceleration, with the $A_2$ parameter of the solution,
* the radial non-gravitational acceleration, with the $A_1$ parameter of the solution.

Tudat has no built-in model for the radial term, so we implement it as a custom acceleration. It is exerted by the
asteroid on itself, and returned in the global frame orientation, as required by custom accelerations.

The acceleration models are created for each solution, since $A_1$ and $A_2$ can differ between solutions.
"""


bodies_to_propagate = [asteroid_name]
central_bodies = [global_frame_origin]


def create_acceleration_models(radial_non_gravitational_parameter, yarkovsky_parameter):
    """Acceleration models of the asteroid, with the non-gravitational parameters A1 and A2 [m/s^2] of a solution."""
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


"""
## Propagation setup
We propagate the heliocentric state of the asteroid from the initial orbit epoch to the close approach time window,
using a variable step RKF7(8) integrator. The geocentric position and velocity of the asteroid are saved as dependent
variables, since they are the quantities from which the close approaches and the B-plane are computed.

The initial orbit epoch can lie before, inside or after the time window (for 2023 VD3, the orbit solution epoch is in
2026, after the 2023 close approach). Tudat sets the direction of the propagation from the sign of the initial time
step: a negative step propagates backward in time, and the time termination condition is then met when the time
drops below the final epoch. The minimum and maximum step sizes are magnitudes, valid in both directions.
* If the epoch is before the window, we propagate forward to the end of the window.
* If the epoch is after the window, we propagate backward to the start of the window.
* If the epoch is inside the window, we run one propagation in each direction and merge the two histories.
"""


dependent_variables_to_save = [
    propagation_setup.dependent_variable.relative_position(asteroid_name, target_body),
    propagation_setup.dependent_variable.relative_velocity(asteroid_name, target_body),
]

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

    validation_settings = propagation_setup.integrator.step_size_validation(1, 86400/2)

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


"""
## Propagate the orbit of each solution
"""


window_start_epoch = close_approaches_start.to_epoch()
window_end_epoch = close_approaches_end.to_epoch()


def geocentric_state_history_of_orbit(initial_orbit):
    """Geocentric state history of a solution over the close approach window, sorted by epoch.

    For a solution with a covariance, the variational equations are integrated as well, and the variational equations
    solvers are returned with the interval they cover, as a list of (first epoch, last epoch, solver).
    """
    with_variational_equations = initial_orbit["covariance"] is not None
    variational_solvers = list()
    initial_orbit_epoch = initial_orbit["epoch"]
    initial_state = initial_state_of_orbit(initial_orbit)
    acceleration_models = create_acceleration_models(initial_orbit["A1"], initial_orbit["A2"])
    final_epochs = list()
    if initial_orbit_epoch < window_end_epoch:
        final_epochs.append(window_end_epoch)  # forward
    if initial_orbit_epoch > window_start_epoch:
        final_epochs.append(window_start_epoch)  # backward
    history = dict()
    for final_epoch in final_epochs:
        print(f"\nPropagating {initial_orbit['label']} {'forward' if final_epoch > initial_orbit_epoch else 'backward'} "
              f"from {DateTime.from_epoch(initial_orbit_epoch).to_iso_string()[:10]} to "
              f"{DateTime.from_epoch(final_epoch).to_iso_string()[:10]} TDB")
        propagated_history, variational_solver = propagate_geocentric_state(
            initial_state, initial_orbit_epoch, acceleration_models, final_epoch, with_variational_equations
        )
        history.update(propagated_history)
        if variational_solver is not None:
            variational_solvers.append((min(propagated_history), max(propagated_history), variational_solver))
    # Sort by epoch: a backward propagation does not necessarily return the epochs in increasing order, and the
    # local minimum search below assumes neighbouring rows are neighbouring epochs
    return dict(sorted(history.items())), variational_solvers



"""
## Find the close approaches
The close approaches are found from the propagated orbit only, independently of the SBDB. They are the local minima
of the geocentric distance within the time window. Each minimum is first located at the integration steps, and then
refined with a bounded scalar minimisation of the geocentric distance between the two neighbouring steps. To do so,
the geocentric state history is interpolated with an 8th order Lagrange interpolator.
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
The steps below are implemented in tudat by the function `compute_b_plane_coordinates` of the
`tudatpy.astro.close_encounters` module. It takes the relative (here geocentric) state, the gravitational parameter
of the encountered body and a reference direction, and returns a `BPlaneData` object, with the velocity at infinity,
the impact parameter, the B vector, the axes of the B-plane and the components $B_T$ and $B_R$.

### Velocity at infinity
With respect to the Earth, the asteroid is on a hyperbolic orbit, so its osculating semi-major axis is negative.
The velocity at infinity follows from the energy integral, $v_\\infty = \\sqrt{\\mu / -a} = \\sqrt{v^2 - 2\\mu / r}$.

### Direction of the velocity at infinity
The incoming asymptote direction $\\hat{S}$ is computed from the eccentricity vector (perifocal direction $\\hat{P}$)
and the angular momentum vector:

$$\\hat{S} = \\frac{1}{e} \\hat{P} + \\sqrt{1 - \\frac{1}{e^2}} \\, \\hat{Q}, \\qquad \\hat{Q} = \\hat{h} \\times \\hat{P}$$

### B-plane reference frame
The axes of the B-plane are defined by a reference vector $\\hat{V}$, which is an input of the function:
$\\hat{T} = (\\hat{V} \\times \\hat{S}) / |\\hat{V} \\times \\hat{S}|$ is perpendicular to both $\\hat{V}$ and $\\hat{S}$, and
$\\hat{R} = \\hat{S} \\times \\hat{T}$ completes the right-handed triad. The choice of $\\hat{V}$ is a convention: with the $-z$
axis of the ICRF (J2000 equatorial) frame, $\\hat{T}$ lies in the equatorial plane, and the B-plane coordinates are the
same as those of NASA's General Mission Analysis Tool (GMAT) in the Earth MJ2000 equatorial frame (Kizner's
definition). $\\hat{V}$ must not be parallel to $\\hat{S}$, otherwise $\\hat{T}$ is undefined.

Note that the ordering $\\hat{S} \\times \\hat{T}$ is the one for which the expressions of $B_T$ and $B_R$ given below hold.
With $\\hat{R} = \\hat{T} \\times \\hat{S}$, the sign of both $\\hat{R}$ and $B_T$ would flip.

### Impact parameter and its projections
The B vector points from the centre of the Earth to the point where the incoming asymptote crosses the B-plane.
Its norm is the impact parameter $B = h / v_\\infty$, and its components along $\\hat{T}$ and $\\hat{R}$ follow
directly from the angular momentum.

### Öpik coordinates
The choice of the reference vector $\\hat{V}$ is a convention. Studies of asteroid encounters usually adopt the
coordinates $(\\xi, \\zeta)$ of the Öpik theory, which are related to the geometry of the two heliocentric orbits:
$\\xi$ to their minimum distance, and $\\zeta$ to the timing of the encounter. Their axes are defined by:
* $\\hat{\\eta}$ along the geocentric velocity of the asteroid, i.e. $\\hat{S}$,
* $\\hat{\\zeta}$ opposite to the projection of the heliocentric velocity of the Earth $\\vec{V}_\\oplus$ on the B-plane,
* $\\hat{\\xi} = \\hat{\\eta} \\times \\hat{\\zeta}$, completing the right-handed triad.

These coordinates are computed with `close_encounters.compute_opik_coordinates`, see below. The B-plane coordinates
$(B_T, B_R)$ are computed with the default reference vector of `compute_b_plane_coordinates`, the $-z$ axis of the
ICRF.

The `BPlaneData` object also provides the rotation matrix from the frame of the input state to the B-plane frame,
whose rows are $(\\hat{T}, \\hat{R}, \\hat{S})$. It is used below to project the B vector of one trace on the axes of
another one, to compare two traces in a common frame.
"""


earth_gravitational_parameter = bodies.get(target_body).gravitational_parameter


def compute_b_plane(geocentric_state):
    """B-plane of a hyperbolic geocentric state, with the default reference vector (-z axis of the ICRF)."""
    b_plane = close_encounters.compute_b_plane_coordinates(geocentric_state, earth_gravitational_parameter)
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
## SBDB-only traces
The SBDB close approach data contain the closest approach distance $r_p$ and the velocity at infinity $v_\\infty$,
but no information on the orientation of the encounter. From these two quantities alone, the conservation of
energy and angular momentum along the osculating hyperbola give the impact parameter

$$B = r_p \\sqrt{1 + \\frac{2\\mu}{r_p v_\\infty^2}}$$

but not its components $B_T$ and $B_R$. The SBDB-only trace is therefore known only up to a rotation in the
B-plane: it is the circle of radius $B$ around the Earth. The tudat trace must lie on this circle if the tudat and
JPL orbits agree.
"""


sbdb_impact_parameters = sbdb_closest_approach_distances * np.sqrt(
    1.0 + 2.0 * earth_gravitational_parameter / (sbdb_closest_approach_distances * sbdb_v_inf**2)
)


"""
## JPL traces from Horizons
To also obtain the components $B_T$ and $B_R$ from JPL, we query JPL Horizons for the geocentric state of the asteroid
at each SBDB close approach epoch. Horizons integrates the same JPL orbit solution used by the SBDB (including its
non-gravitational parameters) with JPL's own software. The states are given in the ICRF, with epochs in TDB, and we
apply the same B-plane computation as for tudat. The JPL trace is therefore fully independent of the tudat
propagation.
"""


horizons_query = HorizonsQuery(
    query_id=asteroid_name,
    query_type="smallbody",
    location=f"500@{spice.convert_body_name_to_naif_id(target_body)}",
    epoch_list=sbdb_close_approach_epochs,
)


def horizons_cartesian_states(query, frame_orientation="J2000"):
    """Horizons states as an n x 7 array [epoch (s since J2000 TDB), x, y, z (m), vx, vy, vz (m/s)].

    Same output as HorizonsQuery.cartesian, which cannot be used for epochs after the end of tudat's leap second table
    (e.g. a close approach in 2034): besides the TDB epochs, it adds a UTC epoch column to the table, and the TDB to
    UTC conversion needs the number of leap seconds (TAI - UTC) at that epoch, which is unknown for future epochs
    (tudatpy issue #1098, fixed in the same way in tudatpy on the branch fix/horizons_mpc_leapseconds_bug).

    The UTC epochs are not needed: the epochs of a Horizons vector table are given in TDB (column datetime_jd, Julian
    day in TDB), which is also the time scale of tudat. Converting them to seconds since J2000 TDB is therefore a pure
    change of units, (JD - 2451545.0) * 86400 s, without any time scale conversion and hence without leap seconds.
    """
    # Raw Horizons vector table: epochs as Julian days (TDB), positions in au, velocities in au/day
    table = query.vectors(frame_orientation=frame_orientation).to_pandas()
    # TDB Julian day -> seconds since J2000 TDB: change of units only (resolution of about 40 microseconds)
    epochs = [time_representation.julian_day_to_seconds_since_epoch(float(julian_day))
              for julian_day in table["datetime_jd"]]
    # au and au/day -> m and m/s, with the same constants as HorizonsQuery.cartesian
    positions = table[["x", "y", "z"]].to_numpy(dtype=float) * constants.ASTRONOMICAL_UNIT
    velocities = table[["vx", "vy", "vz"]].to_numpy(dtype=float) * constants.ASTRONOMICAL_UNIT / constants.JULIAN_DAY
    return np.column_stack([epochs, positions, velocities])


# One row per epoch: [epoch (s since J2000 TDB), x, y, z (m), vx, vy, vz (m/s)], with ICRF axes
horizons_states = horizons_cartesian_states(horizons_query)


jpl_b_planes = [
    compute_b_plane(state[1:])
    for state in horizons_states
]


"""
### Öpik coordinates with `compute_opik_coordinates`
The Öpik coordinates $(\\xi, \\zeta)$ are computed with `close_encounters.compute_opik_coordinates`. The function takes the geocentric state, the gravitational
parameter of the Earth and the heliocentric state of the Earth, and follows Valsecchi et al. (2003): $\\hat{\\eta}$ is
along the incoming asymptote, $\\hat{\\zeta}$ is opposite to the projection on the B-plane of the direction of motion
of the Earth, and $\\hat{\\xi} = \\hat{\\eta} \\times \\hat{\\zeta}$. The direction of motion of the Earth is the
transverse component $\\vec{v} - (\\vec{v} \\cdot \\hat{r}) \\hat{r}$ of its heliocentric velocity (the $Y$ axis of the
planetocentric Öpik frame). Using the full heliocentric velocity of the Earth as reference vector of
`compute_b_plane_coordinates` instead would rotate the axes by the flight path angle of the Earth (up to about 1
degree), which is why the Öpik coordinates are computed with this function.

Unlike the coordinates above, which are all projected on the axes of the JPL B-plane, the Öpik coordinates of each
trace are given in its own Öpik frame, defined by its own incoming asymptote and the heliocentric state of the Earth
at its own closest approach epoch, as returned by the function. The differences between two traces therefore also
contain the (small) differences between their frames.
"""


def earth_heliocentric_state(epoch):
    """Heliocentric state of the Earth (not of the Earth-Moon barycentre), in the global frame orientation [m, m/s]."""
    return spice.get_body_cartesian_state_at_epoch(target_body, "Sun", global_frame_orientation, "NONE", epoch)


def b_plane_covariance_on_own_axes(geocentric_state, relative_acceleration, state_covariance):
    """Covariance of the B-plane coordinates (B_T, B_R) of a trace, on the axes of its own B-plane [m^2].

    The covariance of the geocentric state at the close approach (equal to the covariance of the heliocentric state,
    since the ephemeris of the Earth is not uncertain) is mapped on the B-plane with the partials J M of Farnocchia et
    al. (2019, Eq. 30): M accounts for the shift of the close approach epoch of the varied trajectories, and J are the
    partials of the B vector projected on the fixed axes of the B-plane of the trace (Eq. 22).
    """
    variation_matrix = close_encounters.compute_close_approach_state_variation_matrix(
        geocentric_state, relative_acceleration
    )
    partials = close_encounters.compute_b_plane_coordinates_partials(
        geocentric_state, earth_gravitational_parameter, use_nominal_b_plane_axes=True
    ) @ variation_matrix
    return partials @ state_covariance @ partials.T


def covariance_on_axes(covariance_on_own_axes, b_plane, axes):
    """Covariance on the B-plane of a trace, expressed on two other axes (rows of `axes`, 2 x 3) [m^2].

    The (T, R) axes of the B-plane of the trace are projected on the given axes. For the axes of another B-plane (the
    JPL one), this neglects the small tilt between the two B-planes; the Öpik axes of the trace lie on its own B-plane.
    """
    own_axes_on_axes = axes @ np.column_stack([b_plane["b_plane"].t_unit_vector, b_plane["b_plane"].r_unit_vector])
    return own_axes_on_axes @ covariance_on_own_axes @ own_axes_on_axes.T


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


def compute_opik(geocentric_state, epoch):
    """Öpik coordinates (xi, zeta) [m] of a geocentric state at epoch, with compute_opik_coordinates."""
    return np.asarray(close_encounters.compute_opik_coordinates(
        geocentric_state, earth_gravitational_parameter, earth_heliocentric_state(epoch)
    ))


def opik_axes(geocentric_state, epoch):
    """Unit vectors of the Öpik xi and zeta axes of a geocentric state at epoch (rows, 2 x 3).

    As in compute_opik_coordinates, xi is along the T axis and zeta opposite to the R axis of the B-plane computed with
    the Öpik reference direction.
    """
    b_plane = close_encounters.compute_b_plane_coordinates(
        geocentric_state, earth_gravitational_parameter,
        reference_direction=close_encounters.compute_opik_reference_direction(earth_heliocentric_state(epoch)),
    )
    return np.vstack([b_plane.t_unit_vector, -b_plane.r_unit_vector])

# Öpik coordinates of the JPL traces, from the Horizons states at the SBDB close approach epochs
jpl_opik_coordinates = [compute_opik(state[1:], state[0]) for state in horizons_states]

"""
## Tudat traces and comparison with JPL
For each solution and each close approach listed by the SBDB, we take the close approach of the solution closest
in time, and compute its B-plane trace from the propagated geocentric state of that solution.

Each trajectory has its own B-plane, perpendicular to its own incoming asymptote $\\hat{S}$, with its own axes. To compare
the two traces without mixing frames, the tudat B vector is projected on the axes of the JPL B-plane: the differences
below are therefore computed in a common frame. The component of the difference along $\\hat{S}_{JPL}$, perpendicular to
the JPL B-plane, is also given as a diagnostic: it is not part of the distance between the traces, but measures the
tilt between the two B-planes, i.e. how much the projection on the JPL B-plane neglects.

The close approaches are selected from the SBDB within `maximum_distance` of the Earth. For close approaches far
outside the Earth's sphere of influence (about 0.006 au, i.e. about 0.9 million km), the motion of the asteroid is
dominated by the Sun, the geocentric orbit is almost a straight line ($B \\approx r_p$), and the B-plane trace is
only a formal description of the encounter. Moreover, the geocentric distance changes very slowly around such a
distant minimum, so its epoch is poorly defined.
"""


earth_radius = spice.get_average_radius(target_body)

# One entry per SBDB close approach, with the JPL references and the traces of all solutions
close_approaches = [
    {
        "sbdb_date": wanted_approaches["cd"][index_sbdb],
        "sbdb_epoch": sbdb_epoch,
        "sbdb_distance": sbdb_closest_approach_distances[index_sbdb],
        "sbdb_v_inf": sbdb_v_inf[index_sbdb],
        "sbdb_B": sbdb_impact_parameters[index_sbdb],
        "jpl": jpl_b_planes[index_sbdb],
        "jpl_coordinates": selected_coordinates(jpl_b_planes[index_sbdb]),
        "jpl_opik": jpl_opik_coordinates[index_sbdb],
        "solutions": list(),
    }
    for index_sbdb, sbdb_epoch in enumerate(sbdb_close_approach_epochs)
]

for initial_orbit in initial_orbits:
    geocentric_state_history, variational_solvers = geocentric_state_history_of_orbit(initial_orbit)
    geocentric_state_interpolator, tudat_close_approach_epochs = find_close_approaches(geocentric_state_history)
    if tudat_close_approach_epochs.size == 0:
        raise RuntimeError(f"No close approach found in the window for {initial_orbit['label']}")
    print(f"\nClose approaches of {asteroid_name} to the {target_body} found by tudat ({initial_orbit['label']}):")
    for epoch in tudat_close_approach_epochs:
        distance = np.linalg.norm(geocentric_state_interpolator.interpolate(epoch)[:3])
        print(f"  {DateTime.from_epoch(epoch).to_iso_string()} TDB: distance {distance / 1e3:14.1f} km")

    for close_approach in close_approaches:
        tudat_epoch = tudat_close_approach_epochs[
            np.argmin(np.abs(tudat_close_approach_epochs - close_approach["sbdb_epoch"]))
        ]
        b_plane = compute_b_plane(geocentric_state_interpolator.interpolate(tudat_epoch))
        b_plane["label"] = initial_orbit["label"]
        b_plane["epoch"] = tudat_epoch
        # Öpik coordinates (xi, zeta) of the trace, in its own Öpik frame, with compute_opik_coordinates
        b_plane["opik_coordinates"] = compute_opik(geocentric_state_interpolator.interpolate(tudat_epoch), tudat_epoch)
        # The traces are compared in a common frame, the JPL B-plane: the B vector is projected on its axes
        b_plane["coordinates_in_jpl_frame"] = coordinates_in_frame(b_plane["b_plane"].b_vector, close_approach["jpl"])
        b_plane["out_of_jpl_plane"] = np.dot(
            b_plane["b_plane"].b_vector - close_approach["jpl"]["b_plane"].b_vector,
            close_approach["jpl"]["b_plane"].s_unit_vector,
        )
        # Covariance of the trace on the axes of the JPL B-plane (the common frame of all traces, neglecting the small
        # tilt between the B-planes), and on its own Öpik axes, from the covariance of the solution
        b_plane["covariance_in_jpl_frame"] = None
        b_plane["opik_covariance"] = None
        if initial_orbit["covariance"] is not None:
            geocentric_state = geocentric_state_interpolator.interpolate(tudat_epoch)
            covariance_on_own_axes = b_plane_covariance_on_own_axes(
                geocentric_state,
                relative_acceleration_at(geocentric_state_interpolator, tudat_epoch),
                propagated_state_covariance(initial_orbit["covariance"], variational_solvers, tudat_epoch),
            )
            b_plane["covariance_in_jpl_frame"] = covariance_on_axes(
                covariance_on_own_axes, b_plane, close_approach["jpl"]["b_plane"].rotation_matrix_to_b_plane_frame[:2]
            )
            b_plane["opik_covariance"] = covariance_on_axes(
                covariance_on_own_axes, b_plane, opik_axes(geocentric_state, tudat_epoch)
            )
        close_approach["solutions"].append(b_plane)

for close_approach in close_approaches:
    jpl = close_approach["jpl"]
    print(f"\nClose approach of {close_approach['sbdb_date']} TDB (SBDB)")
    print(f"  {'':16} {'SBDB (data only)':>20} {'JPL (Horizons)':>20}")
    print(f"  {'Epoch [TDB]':16} {DateTime.from_epoch(close_approach['sbdb_epoch']).to_iso_string()[:19]:>20}"
          f" {DateTime.from_epoch(close_approach['sbdb_epoch']).to_iso_string()[:19]:>20}")
    for label, sbdb_value, key, unit in [
        ("Distance", close_approach["sbdb_distance"], "distance", "km"),
        ("v_inf", close_approach["sbdb_v_inf"], "v_inf", "km/s"),
        ("B", close_approach["sbdb_B"], "B", "km"),
    ]:
        sbdb_column = f"{sbdb_value / 1e3:20.7f}" if sbdb_value is not None else f"{'n/a':>20}"
        print(f"  {label + ' [' + unit + ']':16} {sbdb_column} {jpl[key] / 1e3:20.7f}")
    for index, name in enumerate(coordinate_names):
        print(f"  {name + ' [km]':16} {'n/a':>20} {close_approach['jpl_coordinates'][index] / 1e3:20.7f}")

    # One row per solution: B-plane coordinates in the JPL frame (common frame for the comparison), and differences
    print(f"  Solutions, in the JPL B-plane frame (differences: solution - JPL):")
    print(f"  {'':34} {'t_CA - t_JPL [s]':>17} {'distance [km]':>15} {'v_inf [km/s]':>13} {'B [km]':>14} "
          f"{coordinate_names[0] + ' [km]':>14} {coordinate_names[1] + ' [km]':>14} {'to JPL [km]':>12} "
          f"{'tilt [km]':>10}")
    for solution in close_approach["solutions"]:
        coordinate_differences = solution["coordinates_in_jpl_frame"] - close_approach["jpl_coordinates"]
        print(f"  {solution['label']:34} {solution['epoch'] - close_approach['sbdb_epoch']:17.3f} "
              f"{solution['distance'] / 1e3:15.4f} {solution['v_inf'] / 1e3:13.7f} {solution['B'] / 1e3:14.4f} "
              f"{solution['coordinates_in_jpl_frame'][0] / 1e3:14.4f} {solution['coordinates_in_jpl_frame'][1] / 1e3:14.4f} "
              f"{np.linalg.norm(coordinate_differences) / 1e3:12.4f} {solution['out_of_jpl_plane'] / 1e3:10.4f}")

    # Öpik coordinates from compute_opik_coordinates, each trace in its own Öpik frame
    print(f"  Öpik coordinates (compute_opik_coordinates), each trace in its own frame (differences: solution - JPL):")
    print(f"  {'':34} {'xi [km]':>16} {'zeta [km]':>16} {'d xi [km]':>12} {'d zeta [km]':>12} {'to JPL [km]':>12}")
    print(f"  {'JPL (Horizons)':34} {close_approach['jpl_opik'][0] / 1e3:16.4f} {close_approach['jpl_opik'][1] / 1e3:16.4f}")
    for solution in close_approach["solutions"]:
        opik_differences = solution["opik_coordinates"] - close_approach["jpl_opik"]
        print(f"  {solution['label']:34} {solution['opik_coordinates'][0] / 1e3:16.4f} "
              f"{solution['opik_coordinates'][1] / 1e3:16.4f} {opik_differences[0] / 1e3:12.4f} "
              f"{opik_differences[1] / 1e3:12.4f} {np.linalg.norm(opik_differences) / 1e3:12.4f}")

    # Covariance ellipses on the JPL B-plane: 1-sigma semi-axes, direction of the semi-major axis, and distance of the
    # JPL trace from the trace of the solution in sigma (Mahalanobis distance, linear)
    print("  Covariance on the B-plane (JPL frame), 1-sigma:")
    print(f"  {'':34} {'semi-major [km]':>16} {'semi-minor [km]':>16} {'angle of major axis [deg]':>26} "
          f"{'JPL trace [sigma]':>18}")
    for solution in close_approach["solutions"]:
        if solution["covariance_in_jpl_frame"] is None:
            print(f"  {solution['label']:34} {'no covariance':>16}")
            continue
        semi_major, semi_minor, major_axis = ellipse_parameters(solution["covariance_in_jpl_frame"])
        offset = close_approach["jpl_coordinates"] - solution["coordinates_in_jpl_frame"]
        mahalanobis = np.sqrt(offset @ np.linalg.solve(solution["covariance_in_jpl_frame"], offset))
        print(f"  {solution['label']:34} {semi_major / 1e3:16.4f} {semi_minor / 1e3:16.4f} "
              f"{np.rad2deg(np.arctan2(major_axis[1], major_axis[0])):26.4f} {mahalanobis:18.3f}")



"""
## Visualisation
One B-plane per close approach, in thousands of kilometres, in the coordinates $(B_T, B_R)$.
The **trace of each solution** in `SOLUTIONS_LIST` is the point $(B_T, B_R)$ computed from its
propagated orbit, projected on the axes of the JPL B-plane, and the **JPL trace** the point computed from the Horizons
state. The **SBDB-only trace** is the dashed circle of radius $B$ computed from the SBDB distance and velocity at
infinity. The inset shows the traces of all solutions and the SBDB-only trace relative to the JPL trace, in kilometres.
For the solutions with a covariance, the 1-sigma (solid) and 3-sigma (dashed) ellipses of their covariance mapped on
the B-plane are drawn around their trace, in the colour of the solution.
The Earth and its capture cross section, whose radius is
$b_\\oplus = R_\\oplus \\sqrt{1 + 2\\mu / (R_\\oplus v_\\infty^2)}$, are also shown: any asteroid with $B < b_\\oplus$
impacts the Earth. For distant approaches, they are too small to be visible.
"""


fig, axes = plt.subplots(1, len(close_approaches), figsize=(6.5 * len(close_approaches), 7.5), squeeze=False)

def circle_points(radius, tolerance=1.0, maximum_number_of_points=2_000_000):
    """Points of a circle [m], sampled so that the drawn polygon deviates from the circle by at most `tolerance` [m].

    A coarse sampling would draw each chord inside the circle by up to radius * (1 - cos(pi / n)): for the SBDB-only
    trace (radius of about 490 000 km in 2023), 720 segments would deviate by about 5 km, more than the distance between
    the traces, so that the circle would appear on the wrong side of them when zooming in.
    """
    number_of_points = int(np.ceil(np.pi / np.arccos(1.0 - min(tolerance / radius, 1.0)))) + 1
    angles = np.linspace(0.0, 2.0 * np.pi, min(max(number_of_points, 361), maximum_number_of_points))
    return radius * np.cos(angles), radius * np.sin(angles)

# One colour and marker per solution, the same in the main plot and in the inset
solution_colors = plt.get_cmap("tab10")
solution_markers = ["x", "+", "^", "v", "s", "D", "P", "*", "<", ">"]

for ax, close_approach in zip(axes[0], close_approaches):
    solutions = close_approach["solutions"]
    capture_radius = close_encounters.compute_capture_radius(
        earth_radius, earth_gravitational_parameter, solutions[0]["v_inf"]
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
    for index, solution in enumerate(solutions):
        ax.scatter(
            solution["coordinates_in_jpl_frame"][0] / 1e6,
            solution["coordinates_in_jpl_frame"][1] / 1e6,
            color=solution_colors(index % 10),
            marker=solution_markers[index % len(solution_markers)],
            s=80,
            zorder=4,
            label=solution["label"],
        )
        # 1-sigma (solid) and 3-sigma (dashed) covariance ellipses of the solution
        if solution["covariance_in_jpl_frame"] is not None:
            for number_of_sigmas, linestyle in ((1.0, "-"), (3.0, "--")):
                ellipse = ellipse_points(solution["covariance_in_jpl_frame"], solution["coordinates_in_jpl_frame"],
                                         number_of_sigmas)
                ax.plot(ellipse[0] / 1e6, ellipse[1] / 1e6, color=solution_colors(index % 10), linestyle=linestyle,
                        linewidth=0.9, zorder=3)
    if any(solution["covariance_in_jpl_frame"] is not None for solution in solutions):
        # Legend entries of the ellipses (the colour is the one of each solution)
        ax.plot([], [], color="grey", linestyle="-", label="1$\\sigma$ covariance ellipse")
        ax.plot([], [], color="grey", linestyle="--", label="3$\\sigma$ covariance ellipse")
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.axvline(0.0, color="grey", linewidth=0.5)
    ax.set_aspect("equal")
    ellipse_extent = max(
        [np.abs(ellipse_points(solution["covariance_in_jpl_frame"], solution["coordinates_in_jpl_frame"], 3.0)).max()
         for solution in solutions if solution["covariance_in_jpl_frame"] is not None] + [0.0]
    )
    plot_limit = max(1.3 * max(max(solution["B"] for solution in solutions), close_approach["sbdb_B"]),
                     1.05 * ellipse_extent) / 1e6
    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_xlabel(f"${coordinate_symbols[0]}$ [$10^3$ km]")
    ax.set_ylabel(f"${coordinate_symbols[1]}$ [$10^3$ km]")
    ax.set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)

    # Inset: traces of all solutions and SBDB-only trace relative to the JPL trace, in km
    jpl_b_t, jpl_b_r = close_approach["jpl_coordinates"]
    offsets = np.array([
        solution["coordinates_in_jpl_frame"] - close_approach["jpl_coordinates"] for solution in solutions
    ]) / 1e3
    # Covariance ellipses relative to the JPL trace, in km
    inset_ellipses = [
        (index, number_of_sigmas, linestyle,
         (ellipse_points(solution["covariance_in_jpl_frame"], solution["coordinates_in_jpl_frame"], number_of_sigmas)
          - close_approach["jpl_coordinates"][:, None]) / 1e3)
        for index, solution in enumerate(solutions) if solution["covariance_in_jpl_frame"] is not None
        for number_of_sigmas, linestyle in ((1.0, "-"), (3.0, "--"))
    ]
    # Square window containing the traces of all solutions, their 1-sigma ellipses and the JPL trace (the origin),
    # with a 10% margin
    framed_points = np.vstack([offsets, np.zeros((1, 2))]
                              + [ellipse.T for _, number_of_sigmas, _, ellipse in inset_ellipses if number_of_sigmas == 1.0])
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
    for index, offset in enumerate(offsets):
        ax_inset.scatter(*offset, color=solution_colors(index % 10),
                         marker=solution_markers[index % len(solution_markers)], s=60, zorder=4)
        ax_inset.plot([0.0, offset[0]], [0.0, offset[1]], color=solution_colors(index % 10), linewidth=0.6)
    ax_inset.set_aspect("equal")
    ax_inset.set_xlim(inset_center[0] - inset_half_width, inset_center[0] + inset_half_width)
    ax_inset.set_ylim(inset_center[1] - inset_half_width, inset_center[1] + inset_half_width)
    for index, number_of_sigmas, linestyle, ellipse in inset_ellipses:
        ax_inset.plot(ellipse[0], ellipse[1], color=solution_colors(index % 10), linestyle=linestyle, linewidth=0.7)
    ax_inset.set_title("Solutions $-$ JPL [km]", fontsize=8)
    ax_inset.set_xlabel(f"$\\Delta {coordinate_symbols[0]}$ [km]", fontsize=7)
    ax_inset.set_ylabel(f"$\\Delta {coordinate_symbols[1]}$ [km]", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.grid(True, alpha=0.3)

plt.tight_layout()


"""
### Covariance ellipses in the principal axes of a reference solution
On the B-plane, the semi-minor axis of the ellipses is about six orders of magnitude smaller than the semi-major axis,
so that with equal scales they appear as segments (a logarithmic scale does not help, since it distorts the ellipses
and cannot show negative coordinates). Here all ellipses are drawn on the same axes: the principal axes of the 1-sigma
ellipse of the reference solution `ELLIPSE_REFERENCE_SOLUTION`, centred on its trace, with the semi-major axis in
$10^3$ km and the semi-minor axis in km. The two scales differ, so that the ellipses keep their shape, and the small
angle between the semi-major axis of each ellipse and the one of the reference (given in the legend) appears as a
visible tilt. The left panel shows all traces and the JPL trace, the right panel zooms on the semi-minor axis of the
reference ellipse.
"""


ELLIPSE_REFERENCE_SOLUTION = "JPL published (no C40, VFCC17), ADES"


def plot_ellipses_in_reference_axes(axes_pair, labels, traces, covariances, reference_index, jpl_trace,
                                    coordinate_symbols, title):
    """Draw the traces and 1-sigma/3-sigma ellipses of all solutions on the principal axes of the reference ellipse.

    The abscissa is along the semi-major axis of the reference ellipse [10^3 km], the ordinate along its semi-minor
    axis [km], both relative to the reference trace. axes_pair holds the full view and the zoom on the semi-minor axis.
    """
    reference_semi_major, reference_semi_minor, major_axis = ellipse_parameters(covariances[reference_index])
    # Rows: unit vectors along the semi-major and the semi-minor axes of the reference ellipse
    rotation = np.array([major_axis, [-major_axis[1], major_axis[0]]])
    origin = traces[reference_index]

    def to_reference_axes(points):
        return rotation @ (np.asarray(points).reshape(2, -1) - origin[:, None])

    jpl_point = to_reference_axes(jpl_trace)[:, 0]
    plotted_points = [jpl_point[:, None]]
    for ax in axes_pair:
        ax.scatter(jpl_point[0] / 1e6, jpl_point[1] / 1e3, facecolors="none", edgecolors="black", marker="o", s=120,
                   zorder=5, label="JPL trace (Horizons state)")
    for index, (label, trace, covariance) in enumerate(zip(labels, traces, covariances)):
        color, marker = solution_colors(index % 10), solution_markers[index % len(solution_markers)]
        center = to_reference_axes(trace)[:, 0]
        legend_label = label
        ellipses = []
        if covariance is not None:
            rotated_covariance = rotation @ covariance @ rotation.T
            major = ellipse_parameters(rotated_covariance)[2]
            tilt = np.rad2deg(np.arctan(major[1] / major[0]))
            legend_label = f"{label} (tilt {tilt:+.4f} deg)"
            ellipses = [(ellipse_points(rotated_covariance, center, number_of_sigmas), linestyle)
                        for number_of_sigmas, linestyle in ((1.0, "-"), (3.0, "--"))]
            plotted_points.append(ellipses[-1][0])
        plotted_points.append(center[:, None])
        for ax in axes_pair:
            ax.scatter(center[0] / 1e6, center[1] / 1e3, color=color, marker=marker, s=70, zorder=6,
                       label=legend_label if ax is axes_pair[0] else None)
            for ellipse, linestyle in ellipses:
                ax.plot(ellipse[0] / 1e6, ellipse[1] / 1e3, color=color, linestyle=linestyle, linewidth=0.9)

    plotted_points = np.hstack(plotted_points)
    x_limit = 1.05 * np.abs(plotted_points[0]).max() / 1e6
    y_limit = 1.05 * np.abs(plotted_points[1]).max() / 1e3
    zoom_limit = 4.0 * reference_semi_minor / 1e3
    for ax, ordinate_limit, panel in zip(axes_pair, (y_limit, zoom_limit), ("all traces", "zoom on the reference")):
        ax.plot([], [], color="grey", linestyle="-", label="1$\\sigma$ covariance ellipse")
        ax.plot([], [], color="grey", linestyle="--", label="3$\\sigma$ covariance ellipse")
        ax.axhline(0.0, color="grey", linewidth=0.5)
        ax.axvline(0.0, color="grey", linewidth=0.5)
        ax.set_xlim(-x_limit, x_limit)
        ax.set_ylim(-ordinate_limit, ordinate_limit)
        ax.set_xlabel(f"Along the semi-major axis of the reference [$10^3$ km]")
        ax.set_ylabel(f"Along the semi-minor axis of the reference [km]")
        ax.set_title(f"{title}, {panel}", fontsize=10)
        ax.grid(True, alpha=0.3)
    axes_pair[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.13), ncol=3, fontsize=8)
    axes_pair[0].figure.suptitle(
        f"Reference: {labels[reference_index]}, 1$\\sigma$ {reference_semi_major / 1e3:.0f} km $\\times$ "
        f"{reference_semi_minor / 1e3:.3f} km; axes ${coordinate_symbols[0]}$, ${coordinate_symbols[1]}$ rotated by "
        f"{np.rad2deg(np.arctan2(major_axis[1], major_axis[0])):.4f} deg", fontsize=9, y=0.995)


for close_approach in close_approaches:
    solutions = close_approach["solutions"]
    labels = [solution["label"] for solution in solutions]
    if ELLIPSE_REFERENCE_SOLUTION not in labels or solutions[labels.index(ELLIPSE_REFERENCE_SOLUTION)][
            "covariance_in_jpl_frame"] is None:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.5))
    plot_ellipses_in_reference_axes(
        axes, labels, [solution["coordinates_in_jpl_frame"] for solution in solutions],
        [solution["covariance_in_jpl_frame"] for solution in solutions], labels.index(ELLIPSE_REFERENCE_SOLUTION),
        close_approach["jpl_coordinates"], coordinate_symbols,
        f"{asteroid_name}, {close_approach['sbdb_date']}, B-plane",
    )
    fig.tight_layout()


"""
### B-plane in Öpik coordinates
Same plot as above, with the $(\\xi, \\zeta)$ coordinates computed with `compute_opik_coordinates`: the JPL trace
from the Horizons state, and the trace of each solution in its own Öpik frame. The circles (Earth, capture cross
section and SBDB-only trace) do not depend on the orientation of the axes. The inset shows the traces relative to the
JPL trace, in kilometres.
"""


fig, axes = plt.subplots(1, len(close_approaches), figsize=(6.5 * len(close_approaches), 7.5), squeeze=False)
for ax, close_approach in zip(axes[0], close_approaches):
    solutions = close_approach["solutions"]
    jpl_opik = close_approach["jpl_opik"]
    capture_radius = close_encounters.compute_capture_radius(
        earth_radius, earth_gravitational_parameter, solutions[0]["v_inf"]
    )

    earth_x, earth_y = circle_points(earth_radius)
    ax.fill(earth_x / 1e6, earth_y / 1e6, color="tab:blue", alpha=0.6, label=target_body)
    ax.plot(*(coordinate / 1e6 for coordinate in circle_points(capture_radius)),
            color="tab:blue", linewidth=0.8, label="Capture cross section")
    ax.plot(*(coordinate / 1e6 for coordinate in circle_points(close_approach["sbdb_B"])),
            color="tab:green", linestyle="--", label="SBDB-only trace ($B$ from distance and $v_\\infty$)")
    ax.scatter(jpl_opik[0] / 1e6, jpl_opik[1] / 1e6, facecolors="none", edgecolors="black", marker="o", s=160,
               zorder=3, label="JPL trace (Horizons state)")
    for index, solution in enumerate(solutions):
        ax.scatter(solution["opik_coordinates"][0] / 1e6, solution["opik_coordinates"][1] / 1e6,
                   color=solution_colors(index % 10), marker=solution_markers[index % len(solution_markers)],
                   s=80, zorder=4, label=solution["label"])
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.axvline(0.0, color="grey", linewidth=0.5)
    ax.set_aspect("equal")
    plot_limit = 1.3 * max(max(solution["B"] for solution in solutions), close_approach["sbdb_B"]) / 1e6
    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_xlabel("$\\xi$ [$10^3$ km]")
    ax.set_ylabel("$\\zeta$ [$10^3$ km]")
    ax.set_title(f"{asteroid_name}, close approach of {close_approach['sbdb_date']}\n"
                 f"Öpik coordinates (compute_opik_coordinates)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)

    # Inset: traces of all solutions and SBDB-only trace relative to the JPL trace, in km
    offsets = np.array([solution["opik_coordinates"] - jpl_opik for solution in solutions]) / 1e3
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
    for index, offset in enumerate(offsets):
        ax_inset.scatter(*offset, color=solution_colors(index % 10),
                         marker=solution_markers[index % len(solution_markers)], s=60, zorder=4)
        ax_inset.plot([0.0, offset[0]], [0.0, offset[1]], color=solution_colors(index % 10), linewidth=0.6)
    ax_inset.set_aspect("equal")
    ax_inset.set_xlim(inset_center[0] - inset_half_width, inset_center[0] + inset_half_width)
    ax_inset.set_ylim(inset_center[1] - inset_half_width, inset_center[1] + inset_half_width)
    ax_inset.set_title("Solutions $-$ JPL [km]", fontsize=8)
    ax_inset.set_xlabel("$\\Delta \\xi$ [km]", fontsize=7)
    ax_inset.set_ylabel("$\\Delta \\zeta$ [km]", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.grid(True, alpha=0.3)

plt.tight_layout()


"""
### Öpik covariance ellipses in the principal axes of the reference solution
Same plot as the B-plane one, in the Öpik coordinates $(\\xi, \\zeta)$: each trace and its ellipse are in their own
Öpik frame, as in the Öpik plot above, and are drawn on the principal axes of the ellipse of
`ELLIPSE_REFERENCE_SOLUTION`.
"""


for close_approach in close_approaches:
    solutions = close_approach["solutions"]
    labels = [solution["label"] for solution in solutions]
    if ELLIPSE_REFERENCE_SOLUTION not in labels or solutions[labels.index(ELLIPSE_REFERENCE_SOLUTION)][
            "opik_covariance"] is None:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.5))
    plot_ellipses_in_reference_axes(
        axes, labels, [solution["opik_coordinates"] for solution in solutions],
        [solution["opik_covariance"] for solution in solutions], labels.index(ELLIPSE_REFERENCE_SOLUTION),
        close_approach["jpl_opik"], ("\\xi", "\\zeta"),
        f"{asteroid_name}, {close_approach['sbdb_date']}, Öpik",
    )
    fig.tight_layout()


plt.show()
