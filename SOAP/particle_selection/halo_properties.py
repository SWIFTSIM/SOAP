#!/bin/env python


import numpy as np
import unyt


class SearchRadiusTooSmallError(Exception):
    pass


class HaloProperty:
    def __init__(self, cellgrid):

        # Store parameters needed for halo property calculations
        self.unit_registry = (
            cellgrid.snap_unit_registry
        )  # unyt registry with snapshot units
        self.critical_density = (
            cellgrid.critical_density
        )  # critical density as unyt_quantity
        self.mean_density = cellgrid.mean_density  # mean density as unyt_quantity
        self.a = cellgrid.a  # expansion factor of this snapshot
        self.a_unit = (
            cellgrid.a_unit
        )  # Dimensionless unit used to define comoving quantities
        self.z = cellgrid.z  # redshift of this snapshot
        self.boxsize = cellgrid.boxsize  # boxsize as unyt_quantity
        self.softening_of_parttype = {
            "PartType0": cellgrid.baryon_softening,
            "PartType1": cellgrid.dark_matter_softening,
            "PartType4": cellgrid.baryon_softening,
            "PartType5": cellgrid.baryon_softening,
            "PartType6": cellgrid.nu_softening,
        }  # Softening length of each particle type

        # No density criterion by default
        self.mean_density_multiple = None
        self.critical_density_multiple = None

    # Whether the particles this calculation uses are all of them (True) or only
    # those bound to the halo (False). Calculations which share a
    # SharedHaloParticleData object must agree on this. None means the
    # calculation does not use one.
    inclusive = None

    def shared_key(self, data):
        """
        Return the key identifying the SharedHaloParticleData object this
        calculation would use for the given particle data, or None if it does
        not use one.

        The particle types are part of the key because they determine the order
        in which the arrays are concatenated. Neutrinos are excluded because
        they are never part of those arrays, which is what allows the SO
        calculations to share an object with the inclusive apertures.

        Parameters:
         - data: Dict
           Dictionary containing particle data.
        """
        if self.inclusive is None:
            return None
        types_present = tuple(
            ptype
            for ptype in self.particle_properties
            if ptype in data and ptype != "PartType6"
        )
        return ("SharedHaloParticleData", self.inclusive, types_present)

    def get_shared_particle_data(self, input_halo, data, cache):
        """
        Return the SharedHaloParticleData object this calculation should use,
        taking it from the cache if another calculation has already built the
        same one.

        Parameters:
         - input_halo: Dict
           Dictionary containing properties of the halo read from the halo
           catalogue.
         - data: Dict
           Dictionary containing particle data.
         - cache: ParticleDataCache or None
           Cache shared with the other calculations for this halo. If None, the
           object is built for this calculation's own use.
        """
        # imported here rather than at module scope because
        # SnapshotDatasets imports the property table, which imports this module
        from SOAP.particle_selection.shared_halo_particle_data import (
            SharedHaloParticleData,
        )

        key = self.shared_key(data)

        def build():
            _, inclusive, types_present = key
            return SharedHaloParticleData(
                input_halo,
                data,
                list(types_present),
                inclusive,
                self.snapshot_datasets,
                self.softening_of_parttype,
            )

        if cache is None:
            return build()
        return cache.get(key, build)

    def expected_dataset_names(self):
        """
        Return the set of HDF5 dataset names that this calculation will add
        to halo_result for the current parameter file and run configuration.
        """
        names = set()
        for prop in self.property_list.values():
            # Skip properties disabled in the parameter file
            if not self.property_filters[prop.name]:
                continue
            # Skip non-DMO properties for DMO runs
            if self.category_filter.dmo and not prop.dmo_property:
                continue
            names.add(f"{self.group_name}/{prop.name}")
            if getattr(self, "record_timings", False):
                names.add(f"{self.group_name}/{prop.name}_time")
        return names

    def _get_active_property_specs(
        self, registry, description_kwargs=None, projections=None
    ):
        """
        Pre-resolve active property metadata (units, dtypes, shapes, output keys,
        formatted descriptions, and read-only zero templates) once per calculator
        instance and unit registry, eliminating repeated unyt.Unit string parsing
        and zero-array allocations on every halo.
        """
        # Cache is keyed by registry identity, group name, description template
        # args, and projection tuple so each calculator resolves metadata once.
        desc_key = (
            tuple(sorted(description_kwargs.items()))
            if description_kwargs is not None
            else None
        )
        cache_key = (id(registry), self.group_name, desc_key, projections)
        cache = getattr(self, "_active_prop_specs_cache", None)
        if cache is not None and cache[0] == cache_key:
            return cache[1]

        a_unit = unyt.Unit("a", registry=registry)
        dimless_unit = unyt.Unit("dimensionless", registry=registry)
        specs = []
        dmo = self.category_filter.dmo

        for name, prop in self.property_list.items():
            outputname = prop.name
            # Skip if this property is disabled in the parameter file
            filter_name = self.property_filters[outputname]
            if not filter_name:
                continue
            # Skip non-DMO properties when in DMO run mode
            if dmo and not prop.dmo_property:
                continue

            dtype = prop.dtype
            expected_shape = () if prop.shape == 1 else (prop.shape,)
            unit = unyt.Unit(prop.unit, registry=registry)
            physical = prop.output_physical
            a_exponent = prop.a_scale_exponent
            if not physical:
                unit = unit * a_unit**a_exponent
            is_dimensionless = unit == dimless_unit

            # Shared read-only zero template used when a halo or property is skipped
            raw_zero = np.zeros(expected_shape, dtype=dtype)
            raw_zero.setflags(write=False)
            zero_arr = unyt.unyt_array(
                raw_zero, units=unit, registry=registry, bypass_validation=True
            )
            zero_arr.setflags(write=False)

            description = (
                prop.description.format(**description_kwargs)
                if description_kwargs is not None
                else prop.description
            )
            if projections is None:
                full_key = f"{self.group_name}/{outputname}"
            else:
                full_key = tuple(
                    f"{self.group_name}/{p}/{outputname}" for p in projections
                )
            time_key = f"{self.group_name}/{outputname}_time"

            specs.append(
                (
                    name,
                    outputname,
                    full_key,
                    filter_name,
                    expected_shape,
                    dtype,
                    unit,
                    is_dimensionless,
                    zero_arr,
                    description,
                    physical,
                    a_exponent,
                    time_key,
                )
            )

        self._active_prop_specs_cache = (cache_key, specs)
        return specs

    @staticmethod
    def _convert_property_value(
        val,
        name,
        expected_shape,
        dtype,
        unit,
        is_dimensionless,
        registry,
        halo_index,
        context,
    ):
        """
        Validate shape/units/finiteness and convert a computed property value to
        the target unit and dtype in a single pass.
        """
        assert (
            expected_shape == val.shape
        ), f"Attempting to store {name} with wrong dimensions"
        if is_dimensionless:
            # Dimensionless quantities may be plain numpy arrays or unyt_arrays
            if hasattr(val, "units"):
                assert (
                    val.units is unit or val.units == unyt.dimensionless
                ), f"{name} is not dimensionless"
                raw = val.value
            else:
                raw = val
            arr = np.asarray(raw, dtype=dtype)
        else:
            # Avoid unit conversion when already in the target unit
            raw = (
                val.value
                if (val.units is unit or val.units == unit)
                else val.to_value(unit)
            )
            arr = np.asarray(raw, dtype=dtype)
            err = f"Overflow for halo {halo_index} when calculating {name} in {context}"
            assert np.all(np.isfinite(arr)), err
        # Wrap without re-validating since unit and dtype are already normalised
        return unyt.unyt_array(
            arr, units=unit, registry=registry, bypass_validation=True
        )
