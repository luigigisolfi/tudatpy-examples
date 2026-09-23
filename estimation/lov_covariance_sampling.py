# %% [markdown]
# # Line of Variations Sampling with DELFI-C3
# ## Objectives
# This example shows how to sample the confidence region associated to a nominal Least Squares solution through the **Line of Variations (LOV)** method. You will learn:
#
# * how to compute a **nominal (best-fit) solution** for a spacecraft's initial state from simulated tracking data;
# * how to derive the **weak direction** from the nominal covariance matrix;
# * how to **sample the Line Of Variations (LOV)** by repeatedly re-solving a *constrained* differential correction - one in which the parameter update is forced to remain orthogonal to the (locally re-computed) weak direction - for a range of displacements along that direction;
# * how to **plot the LOV** as a curve in 3D position space.

# %% [markdown]
# ## Import statements


# %%
# Load required standard modules
import numpy as np
from matplotlib import pyplot as plt
from tudatpy.interface import spice
from tudatpy import dynamics
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy.estimation import observable_models_setup, estimation_analysis
from datetime import  datetime
from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.mpc import BatchMPC
from tudatpy import  constants

# %%
# SPICE KERNELS
spice.load_standard_kernels()

# %%
AU = constants.ASTRONOMICAL_UNIT

# %%
"""
Direct inputs:
"""


# %%
target_mpc_code = 433

# %%
observations_start = datetime(2018, 5, 1)
observations_end = datetime(2018, 5, 30)

# %%
# number of iterations for our estimation
number_of_pod_iterations = 6

# %%
# timestep of 20 hours for our estimation
timestep_global = 20 * 3600.0

# %%
# 1 month time buffer used to avoid interpolation errors:
time_buffer = 1 * 31* 86400.0


# %%
# define the frame origin and orientation.
global_frame_origin = "SSB"
global_frame_orientation = "J2000"


# %%
"""
Derived inputs:
"""
target_sbdb = SBDBquery(target_mpc_code)

# %%
mpc_codes = [target_mpc_code]  # the BatchMPC interface requires a list.
target_spkid = target_sbdb.codes_300_spkid  # the ID used by the
target_name = target_sbdb.shortname  # the ID used by the

# %%
print(f"SPK ID for {target_name} is: {target_spkid}")


# %% [markdown]
# ### Retrieving the observations
# We retrieve the observation data using the `BatchMPC` interface. By default, all observation data is retrieved (even the first observations from Witt in 1898!). We filter to only include data between our start and end dates. The command `batch.summary()` gives us a nice summary of the observations we just retrieved. 


# %%
batch = BatchMPC()
batch.get_observations(mpc_codes)
batch.filter(
    epoch_start=observations_start,
    epoch_end=observations_end,
)


# %% [markdown]
# ### Set up the environment
# We now set up the environment, including the bodies to use, the reference frame and frame origin. The ephemerides for all major planets as well as the Earth's Moon are retrieved using spice. 
#
# BatchMPC will automatically generate the body object for Eros, but we still need to specify the bodies to propagate and their central bodies. We can retrieve the list from the BatchMPC object.


# %%
# List the bodies for our environment
bodies_to_create = [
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

# %%
# Create system of bodies
body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation
)

# %%
bodies = environment_setup.create_system_of_bodies(body_settings)

# %%
# Retrieve Eros' body name from BatchMPC and set its centre to enable its propagation
bodies_to_propagate = batch.MPC_objects
central_bodies = [global_frame_origin]


# %% [markdown]
# ### Convert the observations to Tudat
# Now that our system of bodies is ready, we can retrieve the observation collection from the observations batch using the `to_tudat()` method. By setting the `included_satellites` to `None`, we filter out all space-based observations. From the **observation collection** we can also retrieve **observation links**. As you already know from [Covariance estimation example](covariance_estimated_parameters.ipynb), we use the links to define our **observations settings**. This is also where you would add the **bias settings**. For the purpose of this example, we will use the plain **angular position observation settings**, which can process observations with Right Ascension and Declination. We can also retrieve the times for the first and final observations from the batch object in seconds since J2000 TDB, which is what tudat uses internally. We here add our buffer, set previously, to avoid interpolation errors down the line.


# %%
# Transform the MPC observations into a tudat compatible format.
# note that we explicitly exclude all satellite observations in this step by setting included satellites to None.
observation_collection = batch.to_tudat(
    bodies=bodies,
    included_satellites=None,
    apply_star_catalog_debias=True,
    apply_weights_VFCC17=True,
)


# %%
# set create angular_position settings for each link in the list.
observation_settings_list = list()
link_list = list(
    observation_collection.get_link_definitions_for_observables(
        observable_type=observable_models_setup.model_settings.angular_position_type
    )
)

# %%
for link in link_list:
    # add optional bias settings here
    observation_settings_list.append(
        observable_models_setup.model_settings.angular_position(link, bias_settings=None)
    )
# Retrieve the first and final observation epochs and add the buffer
epoch_start_nobuffer = batch.epoch_start
epoch_end_nobuffer = batch.epoch_end

# %%
epoch_start_buffer = epoch_start_nobuffer - time_buffer
epoch_end_buffer = epoch_end_nobuffer + time_buffer


# %% [markdown]
# ### Creating the acceleration settings
# In order to estimate the orbit of Eros, we need to **propagate its initial state**. The propagation can only be performed upon definition of a **dynamical model**. Thus, we need to define the settings of the forces acting on Eros, which will determine its trajectory. We will include:
#
# * **point mass gravity accelerations** for each of the bodies defined before,
# * Schwarzschild **relativistic corrections** for the Sun.
#
# With these accelerations we can generate our **acceleration model for the propagation**. A more realistic acceleration model will yield better results but this is outside the scope of this example. 


# %%
# Define accelerations
accelerations = {
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True),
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

# %%
# Set up the accelerations settings for each body, in this case only Eros
acceleration_settings = {}
for body in batch.MPC_objects:
    acceleration_settings[str(body)] = accelerations

# %%
# create the acceleration models.
acceleration_models = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings, bodies_to_propagate, central_bodies
)


# %% [markdown]
# ### Retrieving an initial guess for Eros' position
# As we mentioned above, we need to propagate an initial state. We use the `SPICE` ephemeris to retrieve a 'benchmark' initial state for Eros at the epoch at the propagation start epoch. We can also use this initial state to set our **initial guess for the estimation**. To define the initial guess, we add a **random uniform offset** of +/- 1 million kilometers for the position and 100 m/s for the velocity. Adding this random offset to the `SPICE` initial state should not have a strong influence on the final results, and it is added in order to keep the tutorial representative (in real-world cases we might not have such a good initial guess!)


# %%
# benchmark state for later comparison retrieved from SPICE
initial_states = spice.get_body_cartesian_state_at_epoch(
    target_spkid,
    global_frame_origin,
    global_frame_orientation,
    "NONE",
    epoch_start_buffer,
)

# %%
# Add random offset for initial guess
rng = np.random.default_rng(seed=1)

# %%
initial_position_offset = 1e6 * 1000
initial_velocity_offset = 100

# %%
initial_guess = initial_states.copy()
initial_guess[0:3] += (2 * rng.random(3) - 1) * initial_position_offset
initial_guess[3:6] += (2 * rng.random(3) - 1) * initial_velocity_offset

# %%
print("Error between the real initial state and our initial guess:")
print(initial_guess - initial_states)


# %% [markdown]
# ### Finalising the propagation setup
# For the integrator we use the fixed timestep RKF-7(8) setting our initial time to the time of the batch's final observation - buffer. We then set the termination to stop at the time of the batch's oldest observation plus buffer. These two settings are then the final pieces to create our propagation settings. 


# %%
# Create numerical integrator settings
integrator_settings = propagation_setup.integrator.runge_kutta_variable_step_size(
    timestep_global,
    propagation_setup.integrator.CoefficientSets.rkf_78,
    timestep_global,
    timestep_global,
    1.0,
    1.0,
)

# %%
# Terminate at the time of oldest observation
termination_condition = propagation_setup.propagator.time_termination(epoch_end_buffer)


# %%
# Create propagation settings
propagator_settings = propagation_setup.propagator.translational(
    central_bodies=central_bodies,
    acceleration_models=acceleration_models,
    bodies_to_integrate=bodies_to_propagate,
    initial_states=initial_guess,
    initial_time=epoch_start_buffer,
    integrator_settings=integrator_settings,
    termination_settings=termination_condition,
)


# %% [markdown]
# ## Setting Up the estimation
# With the observation collection, the environment and propagations settings ready we can now begin setting up our estimation. 
# In this example **we will simply estimate the position of Eros** and as such only include an **initial states parameter**.


# %%
# Setup parameters settings to propagate the state transition matrix
nominal_parameter_settings = parameters_setup.initial_states(
    propagator_settings, bodies
)

# %%
# Create the parameters that will be estimated
nominal_parameters_to_estimate = parameters_setup.create_parameter_set(
    nominal_parameter_settings, bodies, propagator_settings
)


# %% [markdown]
# The `Estimator` object collects the environment, observation settings and propagation settings. We also create an `EstimationInput` object and provide it our observation collection retrieved from `.to_tudat()`. Our maximum iterations steps was set to 6.


# %%
# Create the estimator and simulate the (single, shared) set of observations used throughout this example
estimator = estimation_analysis.Estimator(
    bodies,
    nominal_parameters_to_estimate,
    observation_settings_list,
    propagator_settings)

# %%
# Perform the (unconstrained) nominal estimation
nominal_convergence_checker = estimation_analysis.estimation_convergence_checker(maximum_iterations=5)
nominal_estimation_input = estimation_analysis.EstimationInput(
    observations_and_times=observation_collection,
    convergence_checker=nominal_convergence_checker)
nominal_estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True)

# %%
nominal_output = estimator.perform_estimation(nominal_estimation_input)

# %%
nominal_state = nominal_output.final_parameters
nominal_covariance = nominal_output.covariance

# %%
print(f'Nominal (best-fit) state:\n{nominal_state}\n')
print(f'Formal errors of nominal solution:\n{nominal_output.formal_errors}\n')
print(f"Eigenvectors: {np.linalg.eigh(nominal_covariance)[0]}")


# %% [markdown]
# ## 2) Sample the LOV via constrained differential correction
# The weak direction is the eigenvector of the (nominal) covariance matrix associated with its **largest eigenvalue** - i.e. the direction in which the solution is least well determined. We use this direction to walk away from the nominal solution in both directions, at each step:
#
# 1. Displacing the current state by a fixed multiple of the local uncertainty ($\sigma$) along the current weak direction;
# 2. Re-running a **constrained** differential correction, using the new `ConstrainedTranslationalStateParameter`, which forces the parameter update to remain orthogonal to the weak direction (freezing that one combination of state components while re-fitting all others to the same, unchanged tracking data);
# 3. Re-computing the weak direction from the *local, unconstrained* covariance at the newly-corrected point, before taking the next step. This is what the `set_weak_direction` method - reachable from the live parameter object via `EstimatableParameterSet.parameters_for_parameter_type` - is for: the weak direction is not fixed once and for all, but re-evaluated at each point along the (generally curved) LOV. Note that the *unconstrained* covariance is used to pick this direction - the covariance of the constrained fit itself is entangled with whichever combination was just frozen to reach that point, and is not a reliable indicator of the true local weak direction (it is, however, exactly what should be used to visualize the uncertainty *at* that LOV point, as done in section 4 below).

# %%
def get_dominant_eigendirection(covariance, previous_direction=None):
    """Return the (unit) eigenvector of `covariance` with the largest eigenvalue, and the associated standard deviation.
    If `previous_direction` is given, the sign of the eigenvector is flipped (if needed) to keep it aligned with it,
    preventing the direction from flipping discontinuously from one LOV point to the next."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    dominant_index = np.argmax(eigenvalues)
    direction = eigenvectors[:, dominant_index]
    direction = direction / np.linalg.norm(direction)
    if previous_direction is not None and np.dot(direction, previous_direction) < 0:
        direction = -direction
    sigma = np.sqrt(eigenvalues[dominant_index])
    return direction, sigma


# %%
def compute_local_unconstrained_covariance(state):
    """Evaluate the ordinary, unconstrained covariance at the given state. Used to determine the true local weak
    direction at each LOV point - as opposed to the covariance of the constrained fit used to reach that point,
    which is entangled with whichever combination of state components happened to be frozen by that constraint,
    and is therefore NOT a reliable indicator of where to walk next (see get_dominant_eigendirection below)."""
    nominal_parameters_to_estimate.parameter_vector = state
    local_covariance_input = estimation_analysis.CovarianceAnalysisInput(observation_collection)
    local_covariance_input.define_covariance_settings(reintegrate_variational_equations=True)
    local_covariance_output = estimator.compute_covariance(local_covariance_input)
    return local_covariance_output.covariance


# %%
nominal_weak_direction, nominal_sigma = get_dominant_eigendirection(nominal_covariance)
print(f'Weak direction of the nominal solution:\n{nominal_weak_direction}\n')
print(f'Associated standard deviation: {nominal_sigma:.6e}\n')

# %%
# Create the constrained parameter set and estimator once, and reuse them for every sampled point
constrained_parameter_settings = [parameters_setup.constrained_initial_states(
"433", nominal_state, nominal_weak_direction, global_frame_origin, global_frame_orientation)]
constrained_parameters_to_estimate = dynamics.parameters_setup.create_parameter_set(
    constrained_parameter_settings, bodies, propagator_settings)
constrained_estimator = estimation_analysis.Estimator(
    bodies,
    constrained_parameters_to_estimate,
    observation_settings_list,
    propagator_settings)

# %%
# Retrieve the live constrained parameter object, so its weak direction can be updated between steps
constrained_parameter_identifier = (
    parameters_setup.EstimatableParameterTypes.constrained_initial_body_state_type, ("433", "") )
constrained_parameter_object = constrained_parameters_to_estimate.parameters_for_parameter_type(
    constrained_parameter_identifier )[0]

# %%
constrained_convergence_checker = estimation_analysis.estimation_convergence_checker(maximum_iterations=3)

# %%
# Number of sampled points on each side of the nominal solution, and step size (in units of the local sigma)
number_of_steps_per_branch = 10
step_size_in_sigma = 0.1

# %%
# Size of the (translational) state block. Because the constrained parameter adds one linear constraint, the
# raw covariance returned for a constrained estimation is (state_size + 1) x (state_size + 1): the constrained
# least-squares solve is performed via a Lagrange multiplier, whose row/column is appended to the state block.
# Only the leading state_size x state_size block corresponds to the actual state covariance.
state_size = nominal_state.size

# %%
def sample_lov_branch(sign):
    """Walk away from the nominal solution in the direction `sign` (+1 or -1), sampling the LOV via a sequence of
    constrained differential corrections. At each step, the weak direction is re-computed from the covariance of
    the previous point, so the walk follows the (possibly curved) LOV rather than a straight line."""
    branch_states = []
    branch_covariances = []

    current_state = nominal_state.copy()
    current_weak_direction = nominal_weak_direction.copy()
    current_sigma = nominal_sigma

    for _ in range(number_of_steps_per_branch):
        print("Updated weak direction:", current_weak_direction)
        # Displace the current state along the current weak direction
        #state_guess = current_state + sign * step_size_in_sigma * current_sigma * current_weak_direction
        state_guess = current_state + sign * (step_size_in_sigma * current_sigma) * current_weak_direction
        # Reset the constrained parameter to the displaced state, and update its weak direction
        constrained_parameters_to_estimate.parameter_vector = state_guess
        constrained_parameter_object.set_weak_direction(current_weak_direction)

        # Run the constrained differential correction
        constrained_estimation_input = estimation_analysis.EstimationInput(
            observation_collection,
            convergence_checker=constrained_convergence_checker)
        constrained_estimation_input.define_estimation_settings(
            reintegrate_variational_equations=True)
        constrained_output = constrained_estimator.perform_estimation(constrained_estimation_input)

        corrected_state = constrained_output.final_parameters
        corrected_covariance = constrained_output.covariance[:state_size, :state_size]

        branch_states.append(corrected_state)
        branch_covariances.append(corrected_covariance)

        # Re-compute the weak direction for the next step, from the *unconstrained* covariance evaluated at the
        # newly-corrected state - not from corrected_covariance, whose eigenstructure is entangled with whichever
        # combination was just frozen to reach that point.
        local_unconstrained_covariance = compute_local_unconstrained_covariance(corrected_state)
        current_weak_direction, current_sigma = get_dominant_eigendirection(
            local_unconstrained_covariance, current_weak_direction)
        current_state = corrected_state

    return branch_states, branch_covariances


# %%
positive_states, positive_covariances = sample_lov_branch(+1)
negative_states, negative_covariances = sample_lov_branch(-1)

# %%
# Assemble the full LOV, ordered from one extreme to the other, with the nominal solution in the middle
lov_states = negative_states[::-1] + [nominal_state] + positive_states
lov_covariances = negative_covariances[::-1] + [nominal_covariance] + positive_covariances
lov_step_labels = list(range(-number_of_steps_per_branch, number_of_steps_per_branch + 1))

# %%
lov_positions = np.array([state[:3] for state in lov_states])

# %%
# Positions relative to the nominal solution, and consistent equal-aspect axis limits for both 3D plots below.
# The absolute, Earth-centered coordinates are on the order of 1e6-1e7 m, while the spread of the LOV itself is
# many orders of magnitude smaller; plotting relative coordinates (as in the covariance analysis example) avoids
# both cluttered absolute-value tick labels and (combined with an equal aspect ratio) a plot that visually
# exaggerates the true, tiny displacements between LOV points.
nominal_position = nominal_state[:3]
lov_positions_relative = lov_positions - nominal_position
nominal_index = number_of_steps_per_branch

# %%
axis_half_range = np.max(np.abs(lov_positions_relative)/(AU)) * 1.1


# %%
def set_equal_relative_position_axes(ax):
    ax.set_xlim(-axis_half_range, axis_half_range)
    ax.set_ylim(-axis_half_range, axis_half_range)
    ax.set_zlim(-axis_half_range, axis_half_range)
    ax.set_box_aspect((1, 1, 1))

# %% [markdown]
# ## 3) Plot the LOV


# %%
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
colormap = plt.get_cmap('coolwarm')
normalized_labels = (np.array(lov_step_labels) - min(lov_step_labels)) / (max(lov_step_labels) - min(lov_step_labels))
colors = colormap(normalized_labels)
ax.plot(lov_positions_relative[:, 0]/(AU), lov_positions_relative[:, 1]/(AU), lov_positions_relative[:, 2]/(AU),
        color='grey', linewidth=1, zorder=1)
ax.scatter(lov_positions_relative[:, 0]/(AU), lov_positions_relative[:, 1]/(AU), lov_positions_relative[:, 2]/(AU),
           c=colors, s=40, zorder=2)
ax.scatter(*lov_positions_relative[nominal_index]/(AU), color='black', marker='*', s=200, label='Nominal solution', zorder=3)
set_equal_relative_position_axes(ax)
ax.set_xlabel('x - x* [AU]')
ax.set_ylabel('y - y* [AU]')
ax.set_zlabel('z - z* [AU]')
ax.set_title('Line of Variations')
ax.legend(loc='upper right')
plt.tight_layout()
plt.show()
