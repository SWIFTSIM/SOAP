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

    def output_dataset_names(self, prop):
        """
        Return the names of the HDF5 datasets this calculation writes for the
        property prop (a Property from the PropertyTable).
        """
        return [f"{self.group_name}/{prop.name}"]

    def output_description(self, prop):
        """
        Return the description this calculation writes for the property prop
        (a Property from the PropertyTable).
        """
        return prop.description

    def expected_metadata(self):
        """
        Return the metadata of every HDF5 dataset that this calculation will
        add to halo_result for the current parameter file and run
        configuration, as a list of
        (name, shape, units, dtype, description, physical, a_exponent)
        tuples sorted by name. This is the same as the metadata returned by
        ResultSet.get_metadata() for halos which have been processed, and is
        used to write the output when there are no halos.
        """
        registry = self.unit_registry
        metadata = []
        for prop in self.property_list.values():
            # Skip properties disabled in the parameter file
            if not self.property_filters[prop.name]:
                continue
            # Skip non-DMO properties for DMO runs
            if self.category_filter.dmo and not prop.dmo_property:
                continue
            shape = (prop.shape,) if prop.shape > 1 else ()
            unit = unyt.Unit(prop.unit, registry=registry)
            if not prop.output_physical:
                unit = unit * unyt.Unit("a", registry=registry) ** prop.a_scale_exponent
            for name in self.output_dataset_names(prop):
                metadata.append(
                    (
                        name,
                        shape,
                        unit,
                        np.dtype(prop.dtype),
                        self.output_description(prop),
                        prop.output_physical,
                        prop.a_scale_exponent,
                    )
                )
            if getattr(self, "record_timings", False):
                metadata.append(
                    (
                        f"{self.group_name}/{prop.name}_time",
                        (),
                        unyt.dimensionless,
                        np.dtype(np.float32),
                        "Time taken in seconds",
                        True,
                        None,
                    )
                )
        return sorted(metadata, key=lambda m: m[0])

    def expected_dataset_names(self):
        """
        Return the set of HDF5 dataset names that this calculation will add
        to halo_result for the current parameter file and run configuration.
        """
        return {metadata[0] for metadata in self.expected_metadata()}
