#!/bin/env python

import time

import numpy as np
import unyt

from SOAP.core import memory_use, shared_array
from SOAP.core.memory_budget import HaloMemoryBudget
from SOAP.core.shared_particle_data import ParticleDataCache
from SOAP.core.dataset_names import mass_dataset, ptypes_for_so_masses
from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
from SOAP.property_table import PropertyTable

# Factor by which to increase search radius when looking for density threshold
SEARCH_RADIUS_FACTOR = 1.2

# Factor by which to increase the region read in around a halo if too small
READ_RADIUS_FACTOR = 1.5

# Radius in Mpc at which we report halos which have a large search radius
REPORT_RADIUS = 20.0


def sphere_profile(mesh, data, centre, radii, boxsize, snap_mass):
    """
    Return the number of particles of all types, and the mass of the types
    used for SO masses, within each of the increasing radii of centre.
    """
    counts = np.zeros(len(radii), dtype=np.int64)
    masses = unyt.unyt_array(np.zeros(len(radii)), units=snap_mass)
    for ptype in data:
        mass = None
        if ptype in ptypes_for_so_masses:
            mass = data[ptype][mass_dataset(ptype)]
        c, m = mesh[ptype].enclosed_profile_periodic(
            centre, radii, data[ptype]["Coordinates"], boxsize, mass
        )
        counts += c
        if m is not None:
            masses += m
    return counts, masses


def process_single_halo(
    mesh,
    unit_registry,
    data,
    halo_prop_list,
    critical_density,
    mean_density,
    boxsize,
    input_halo,
    target_density,
    shared_keys=None,
    memory_budget=None,
):
    """
    This computes properties for one halo and runs on a single
    MPI rank. The first output is a dict of properties of the form

    halo_result[property_name] = (unyt_array, description)

    where the property_name will be used as the HDF5 dataset name
    in the output and the units of the unyt_array determine the unit
    attributes. The second output contains information about how long
    it took to process the halo.

    Two radii are passed in:

    search_radius is an initial guess at the radius we need to fall
    below the specified overdensity threshold. read_radius is the
    radius within which we have all of the particles. If we find that
    the density within read_radius is above the threshold, then we
    didn't read in a large enough region.

    Returns halo_result=None if we need to try again with a larger region.
    """

    swift_mpc = unyt.Unit("swift_mpc", registry=unit_registry)
    snap_length = unyt.Unit("snap_length", registry=unit_registry)
    snap_mass = unyt.Unit("snap_mass", registry=unit_registry)
    snap_density = snap_mass / (snap_length**3)

    # Record which calculations are still to do for this halo
    halo_prop_done = np.zeros(len(halo_prop_list), dtype=bool)

    # Dict to store the results
    halo_result = {}

    # Dict to store timing information for this iteration of
    # attempting to process this halo
    t0_halo = time.time()
    timings = {"n_process": 1}

    # Loop until we fall below the required density
    current_radius = input_halo["search_radius"]
    particle_data = None
    shared_particle_data = None
    while True:
        timings["n_loop"] = timings.get("n_loop", 0) + 1

        # Sanity checks on the radius
        assert current_radius <= input_halo["read_radius"]
        if current_radius > REPORT_RADIUS * swift_mpc:
            print(
                f"Halo index={input_halo['index']} has large search radius {current_radius}"
            )

        # Find the mass and number of particles within the search radius. This
        # doesn't build index arrays, so its memory use doesn't grow with the
        # size of the sphere.
        radii = unyt.unyt_array([current_radius.value], units=current_radius.units)
        n_sphere, mass_in_radii = sphere_profile(
            mesh, data, input_halo["cofp"], radii, boxsize, snap_mass
        )
        n_sphere = int(n_sphere[0])
        mass_total = mass_in_radii[0]

        # Find mean density in the search radius
        density = mass_total / (4.0 / 3.0 * np.pi * current_radius**3)

        # If the density is too high, find in one pass over the region in memory
        # the first radius in the sequence the loop below would try (growing by
        # SEARCH_RADIUS_FACTOR up to read_radius) at which it is low enough,
        # instead of querying every radius in turn.
        if (
            target_density is not None
            and density > target_density
            and current_radius < input_halo["read_radius"]
        ):
            read_radius = input_halo["read_radius"].to(current_radius.units)
            trial = []
            r = current_radius.value
            while r < read_radius.value:
                r = min(r * SEARCH_RADIUS_FACTOR, read_radius.value)
                trial.append(r)
            radii = unyt.unyt_array(trial, units=current_radius.units)
            counts, masses = sphere_profile(
                mesh, data, input_halo["cofp"], radii, boxsize, snap_mass
            )
            densities = masses / (4.0 / 3.0 * np.pi * radii**3)
            below = np.nonzero(densities <= target_density)[0]
            k = below[0] if len(below) > 0 else len(trial) - 1
            timings["n_loop"] += k + 1
            # min() guards against rounding past read_radius in the unit conversion
            current_radius = min(radii[k], input_halo["read_radius"])
            n_sphere = int(counts[k])
            mass_total = masses[k]
            density = densities[k]

        # If we've reached the target density, we can try to compute halo properties
        max_physical_radius_mpc = (
            0.0  # Will store the largest physical radius requested by any calculation
        )
        if target_density is None or density <= target_density:

            particle_data = None
            shared_particle_data = None
            if memory_budget is not None:
                memory_budget.acquire(n_sphere)

            # Find the particles in the sphere
            idx = {}
            for ptype in data:
                pos = data[ptype]["Coordinates"]
                idx[ptype] = mesh[ptype].query_radius_periodic(
                    input_halo["cofp"], current_radius, pos, boxsize
                )

            # Extract particles in this halo
            particle_data = {}
            for ptype in data:
                particle_data[ptype] = {}
                for name in data[ptype]:
                    particle_data[ptype][name] = data[ptype][name].full[idx[ptype], ...]

            # Wrap coordinates to copy closest to the halo centre
            for ptype in particle_data:
                pos = particle_data[ptype]["Coordinates"]
                # Shift halo to box centre, wrap all particles into box, shift halo back
                offset = input_halo["cofp"] - 0.5 * boxsize
                pos[:, :] = ((pos - offset) % boxsize) + offset

            # Cache for quantities derived from these particles which more than
            # one property calculation needs.
            shared_particle_data = ParticleDataCache()
            # The key each calculation will look up, so that an entry can be
            # dropped as soon as no calculation which is still to run needs it.
            if shared_keys is None:
                shared_keys = [hp.shared_key(particle_data) for hp in halo_prop_list]

            # Try to compute properties of this halo which haven't been done yet
            for prop_nr, halo_prop in enumerate(halo_prop_list):
                if halo_prop_done[prop_nr]:
                    # Already have the result for this one
                    continue
                try:
                    t0_halo_prop = time.time()
                    halo_prop.calculate(
                        input_halo,
                        current_radius,
                        particle_data,
                        halo_result,
                        shared_particle_data,
                    )
                except SearchRadiusTooSmallError:
                    # Search radius was too small, so will need to try again with a larger radius.
                    max_physical_radius_mpc = max(
                        max_physical_radius_mpc, halo_prop.physical_radius_mpc
                    )
                    timings[f"{halo_prop.name}_total_time"] = (
                        timings.get(f"{halo_prop.name}_total_time", 0)
                        + time.time()
                        - t0_halo_prop
                    )
                    break
                except Exception as e:
                    # Calculation caused an unexpected error.
                    # Output the halo ID so we can debug this.
                    print(
                        f"Object with HaloCatalogueIndex={input_halo['index']} encountered an error "
                        f"while calculating {halo_prop.name}",
                        flush=True,
                    )
                    raise
                else:
                    # The property calculation worked!
                    halo_prop_done[prop_nr] = True
                    # The total_time value stored in timings will include all previous failed attempts to
                    # calculate this halo prop, so we also store how long the successful attempt took
                    timings[f"{halo_prop.name}_total_time"] = (
                        timings.get(f"{halo_prop.name}_total_time", 0)
                        + time.time()
                        - t0_halo_prop
                    )
                    if f"{halo_prop.name}_final_time" in input_halo:
                        input_halo[f"{halo_prop.name}_final_time"] += (
                            time.time() - t0_halo_prop
                        )

                # Drop any shared particle arrays which none of the calculations
                # still to do for this halo will ask for
                shared_particle_data.keep_only(
                    key
                    for nr, key in enumerate(shared_keys)
                    if nr > prop_nr and not halo_prop_done[nr]
                )

            if memory_budget is not None:
                memory_budget.sample_memory()

            # If we computed all of the properties, we're done with this halo
            if np.all(halo_prop_done):
                break

        # Either the density is still too high or the property calculation failed.
        search_radius = input_halo["search_radius"]
        required_radius = (max_physical_radius_mpc * swift_mpc).to(search_radius.units)
        if required_radius > input_halo["read_radius"]:
            # A calculation has set its physical_radius_mpc larger than the region
            # which we read in, so we can't process the halo on this iteration regardless
            # of the current radius.
            input_halo["search_radius"] = max(search_radius, required_radius)
            timings["process_time"] = time.time() - t0_halo
            return None, timings
        elif current_radius >= input_halo["read_radius"]:
            # The current radius has exceeded the region read in. Will need to redo this
            # halo using current_radius as the starting point for the next iteration.
            input_halo["search_radius"] = max(search_radius, current_radius)
            timings["process_time"] = time.time() - t0_halo
            return None, timings
        else:
            # We still have a large enough region in memory that we can try a larger radius
            current_radius = min(
                current_radius * SEARCH_RADIUS_FACTOR, input_halo["read_radius"]
            )
            current_radius = max(current_radius, required_radius)

    # Store timings
    for k in timings:
        if k in input_halo:
            input_halo[k] += timings[k]
    if "process_time" in input_halo:
        input_halo["process_time"] += time.time() - t0_halo

    # Store input halo quantites
    for name in input_halo:
        result = input_halo_result(name, input_halo[name], unit_registry)
        if result is not None:
            dataset_name, value = result
            halo_result[dataset_name] = value

    return halo_result, None


def input_halo_result(name, value, unit_registry):
    """
    Convert a quantity read from the halo catalogue (or added by SOAP, e.g.
    timings) into the form it is written to the output.

    name          - name of the quantity in the input halo dict
    value         - unyt_array with the value(s) of the quantity
    unit_registry - unyt registry with the snapshot units

    Returns None if the quantity is not written to the output. Otherwise
    returns (dataset_name, (arr, description, physical, a_exponent)) where
    dataset_name is the name of the output dataset and arr the converted value.
    """
    # Skip internal properties we don't need to output
    if name in ("done", "task_id", "read_radius", "search_radius"):
        return None

    # Timing information
    if ("_time" in name) or (name in ["n_loop", "n_process"]):
        dataset_name = f"InputHalos/{name}"
        arr = value
        physical = True
        a_exponent = None
        if "_total_time" in name:
            description = (
                f"Time taken in seconds spent on {name.replace('_total_time', '')}"
            )
        elif "_final_time" in name:
            description = (
                f"Time taken in seconds spent on {name.replace('_final_time', '')}"
                "the final time it was calculated"
            )
        else:
            description = {
                "process_time": "Time taken in seconds in total processing this halo",
                "n_loop": "Number of loops before target density was reached",
                "n_process": (
                    "Number of times this halo was processed (a halo "
                    "will have to be reprocessed if it's target density "
                    "is not reached with the region currently loaded "
                    "in memory)"
                ),
            }[name]

    # Check the property table
    else:
        try:
            prop = PropertyTable.full_property_list[name]
            dataset_name = prop.name
            # We want to store halo finder properties within the InputHalos group
            # Identify them using the fact that they have a prefix
            if "/" in name:
                dataset_name = f"InputHalos/{dataset_name}"

            dtype = prop.dtype
            unit = unyt.Unit(prop.unit, registry=unit_registry)
            description = prop.description
            physical = prop.output_physical
            a_exponent = prop.a_scale_exponent
            if not physical:
                unit = unit * unyt.Unit("a", registry=unit_registry) ** a_exponent
            # unyt_array.to() outputs a float64 array, which is dangerous for integers
            # so don't allow this to happen
            if np.issubdtype(value.dtype, np.integer) or np.issubdtype(
                dtype, np.integer
            ):
                arr = value.astype(dtype)
                assert value.units == unit
            else:
                arr = value.to(unit).astype(dtype)

        # This property not present in PropertyTable. We log this fact
        # to stdout during combine_chunks, rather than doing it here.
        except KeyError:
            dataset_name = f"InputHalos/{name}"
            arr = value
            description = "No description available"
            physical = True
            a_exponent = None

    return dataset_name, (arr, description, physical, a_exponent)


def input_halo_metadata(halo_arrays, unit_registry):
    """
    Return the metadata of the InputHalos datasets which are written for each
    halo, as a list of (name, shape, units, dtype, description, physical,
    a_exponent) tuples sorted by name. This is the same as the metadata
    returned by ResultSet.get_metadata() for halos which have been processed,
    and is used to write the output when there are no halos.

    halo_arrays   - dict of unyt_arrays with the halo catalogue, with one
                    element per halo (which may be zero length)
    unit_registry - unyt registry with the snapshot units
    """
    metadata = []
    for name in halo_arrays:
        # Use a zero length array, so that this works with no halos
        result = input_halo_result(name, halo_arrays[name][:0, ...], unit_registry)
        if result is None:
            continue
        dataset_name, (arr, description, physical, a_exponent) = result
        metadata.append(
            (
                dataset_name,
                arr.shape[1:],
                arr.units,
                arr.dtype,
                description,
                physical,
                a_exponent,
            )
        )
    return sorted(metadata, key=lambda m: m[0])


def process_halos(
    comm,
    unit_registry,
    data,
    mesh,
    halo_prop_list,
    critical_density,
    mean_density,
    boxsize,
    halo_arrays,
    results,
    max_active_ranks=None,
    memory_budget_fraction=0.0,
    memory_bytes_per_particle=200.0,
):
    """
    This uses all of the MPI ranks on one compute node to compute halo properties
    for a single "chunk" of the simulation.

    Each rank returns a dict with the properties of the halos it processed.
    The dict keys are the property names. The values are tuples containing
    (unyt_array, description).

    Halos where done=1 are not processed and don't generate an entry in the
    output arrays.

    If a halo can't be processed because we didn't read enough particles,
    its read_radius is doubled but no entry is generated in the output.

    If max_active_ranks is set, only the first max_active_ranks ranks take
    halos and the rest wait. This limits how many halos are held in memory on
    the node at once.

    If memory_budget_fraction > 0, each rank reserves memory_bytes_per_particle
    times the number of particles in a halo's sphere from a budget of that
    fraction of the node's available memory before copying the particles, and
    waits if there is not enough left (see memory_budget.py).
    """
    # Compute density threshold at this redshift in comoving units:
    # This determines the size of the sphere we use for all other SO quantities.
    # We need to find the minimum density required for any of the halo property
    # calculations
    target_density = None
    for halo_prop in halo_prop_list:
        # Ensure target density is no greater than mean density multiple
        if halo_prop.mean_density_multiple is not None:
            density = halo_prop.mean_density_multiple * mean_density
            if target_density is None or density < target_density:
                target_density = density
        # Ensure target density is no greater than critical density multiple
        if halo_prop.critical_density_multiple is not None:
            density = halo_prop.critical_density_multiple * critical_density
            if target_density is None or density < target_density:
                target_density = density

    # The shared particle data key each calculation uses
    shared_keys = [hp.shared_key(data) for hp in halo_prop_list]

    # Allocate shared storage for a single integer and initialize to zero
    if comm.Get_rank() == 0:
        local_shape = (1,)
    else:
        local_shape = (0,)
    next_task = shared_array.SharedArray(local_shape, np.int64, comm)
    if comm.Get_rank() == 0:
        next_task.full[0] = 0
    next_task.sync()

    memory_budget = HaloMemoryBudget(
        comm, memory_budget_fraction, memory_bytes_per_particle
    )
    if not memory_budget.enabled:
        memory_budget = None

    # Start the clock
    comm.barrier()
    t0_all = time.time()
    min_free_mem_gb = float("inf")

    # Count halos to do
    nr_halos_left = comm.allreduce(np.sum(halo_arrays["done"].local.value == 0))

    # Loop until all halos are done
    nr_halos = len(halo_arrays["index"].full)
    nr_done_this_rank = 0
    nr_halos_this_rank_guess = int(nr_halos_left / comm.Get_size() * 1.5)
    task_time = 0.0
    is_active = (max_active_ranks is None) or (comm.Get_rank() < max_active_ranks)
    while is_active:

        # Check memory usage
        if comm.Get_rank() == 0:
            _, free_mem_gb = memory_use.get_memory_use()
            if free_mem_gb is not None:
                min_free_mem_gb = min(min_free_mem_gb, free_mem_gb)

        # Get a task by atomic incrementing the counter. Don't know how to do
        # an atomic fetch and add in python, so will use MPI RMA calls!
        task_to_do = np.ndarray(1, dtype=np.int64)
        one = np.ones(1, dtype=np.int64)
        next_task.win.Lock(0)
        next_task.win.Fetch_and_op(one, task_to_do, 0)
        next_task.win.Unlock(0)
        task_to_do = int(task_to_do.flat[0])

        # Execute the task, if there's one left
        if task_to_do < nr_halos:
            t0_task = time.time()

            # Skip halos we already did
            if halo_arrays["done"].full[task_to_do].value == 0:

                # Extract the halofinder information for this object (centre, radius, index etc)
                input_halo = {}
                for name in halo_arrays:
                    input_halo[name] = halo_arrays[name].full[task_to_do, ...].copy()

                # Fetch the results for this particular halo
                halo_result, timings = process_single_halo(
                    mesh,
                    unit_registry,
                    data,
                    halo_prop_list,
                    critical_density,
                    mean_density,
                    boxsize,
                    input_halo,
                    target_density if input_halo["is_central"] == 1 else None,
                    shared_keys,
                    memory_budget,
                )
                if memory_budget is not None:
                    memory_budget.release()
                if halo_result is not None:
                    # Store results and flag this halo as done
                    results.append(halo_result)
                    nr_done_this_rank += 1
                    halo_arrays["done"].full[task_to_do] = 1
                    # No need to store timing information, it is contained in halo_result
                else:
                    # We didn't read in a large enough region. Update the shared radius
                    # arrays so that we read a larger region next time and start the
                    # search from whatever radius we had reached this time.
                    new_read_radius = max(
                        input_halo["read_radius"] * READ_RADIUS_FACTOR,
                        input_halo["search_radius"],
                    )
                    # Set the radius around the halo to read in
                    halo_arrays["read_radius"].full[task_to_do] = new_read_radius
                    # Set the initial guess at the radius we need
                    halo_arrays["search_radius"].full[task_to_do] = input_halo[
                        "search_radius"
                    ]
                    # Store the timing information for the next rank that picks up this halo
                    for k in timings:
                        if k in input_halo:
                            halo_arrays[k].full[task_to_do] += timings[k]

            task_time += time.time() - t0_task
        else:
            # We ran out of halos to do
            break

    # Free the shared task counter
    next_task.free()

    budget_stats = None
    if memory_budget is not None:
        budget_stats = memory_budget.finish()
        min_free_mem_gb = min(min_free_mem_gb, budget_stats["min_free_gb"])

    # Count halos left to do
    comm.barrier()
    nr_halos_left = comm.allreduce(np.sum(halo_arrays["done"].local.value == 0))

    # Stop the clock
    comm.barrier()
    t1_all = time.time()

    return (
        t1_all - t0_all,
        task_time,
        nr_halos_left,
        comm.allreduce(nr_done_this_rank),
        min_free_mem_gb,
        budget_stats,
    )
