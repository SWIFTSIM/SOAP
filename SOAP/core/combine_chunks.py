#!/bin/env python

import os
import socket
import time

import h5py
from mpi4py import MPI
import numpy as np
import virgo.mpi.parallel_hdf5 as phdf5
import virgo.mpi.parallel_sort as psort
from virgo.util.partial_formatter import PartialFormatter

from SOAP.catalogue_readers import read_hbtplus
from SOAP.property_calculation.subhalo_rank import compute_subhalo_rank
from SOAP.property_table import PropertyTable
from . import lustre, parallel_io, swift_units
from .mpi_timer import MPITimer


def sub_snapnum(filename, snapnum):
    """
    Substitute the snapshot number into a filename format string
    without substituting the file number.
    """
    from virgo.util.partial_formatter import PartialFormatter

    pf = PartialFormatter()
    filename = pf.format(filename, snap_nr=snapnum, file_nr=None)
    return filename


def compute_descendant_index(track_id, next_data, next_track_id, comm):
    """
    Find the descendant of each subhalo at the next snapshot using the
    HBTplus catalogue for the next snapshot.

    track_id      - TrackId of each subhalo at this snapshot
    next_data     - HBTplus catalogue for the next snapshot, including orphans
                    and descendant information
    next_track_id - TrackId of each resolved subhalo at the next snapshot,
                    in the order of the next SOAP catalogue
    comm          - communicator

    Returns the index of the descendant within the next SOAP catalogue (-1 if
    there is no descendant), and the type of descendant (0=survived,
    1=disrupted, 2=sunk, 3=disrupted with no descendant)
    """
    comm_rank = comm.Get_rank()
    track_id = np.asarray(track_id)

    # Locate each subhalo in the next HBTplus catalogue (including orphans)
    idx = psort.parallel_match(track_id, next_data["TrackId"], comm=comm)
    n_missing = comm.allreduce(np.sum(idx == -1))
    if n_missing > 0:
        if comm_rank == 0:
            print(
                f"{n_missing} TrackIds are missing from the next HBTplus catalogue",
                flush=True,
            )
        comm.Abort(1)
    nbound = psort.fetch_elements(next_data["nr_bound_part"], idx, comm=comm)
    sink_track_id = psort.fetch_elements(next_data["SinkTrackId"], idx, comm=comm)
    desc_track_id = psort.fetch_elements(next_data["DescendantTrackId"], idx, comm=comm)
    nbound = np.asarray(nbound)
    sink_track_id = np.asarray(sink_track_id)
    desc_track_id = np.asarray(desc_track_id)

    # Subhalos which sink become orphans, unless HBTplus was
    # run with MergeTrappedSubhalos=0
    survived = nbound > 0
    n_sunk_resolved = comm.allreduce(np.sum(survived & (sink_track_id != -1)))
    if (n_sunk_resolved > 0) and (comm_rank == 0):
        print(
            f"Warning: {n_sunk_resolved} subhalos have sunk but are still "
            "resolved at the next snapshot, treating them as survived"
        )

    # Classify what happened to each subhalo
    descendant_type = np.ones(track_id.shape[0], dtype=np.int32)
    descendant_type[sink_track_id != -1] = 2
    descendant_type[desc_track_id == -1] = 3
    descendant_type[survived] = 0

    # If the subhalo survived then its descendant has the same TrackId. Otherwise
    # we use the subhalo that received the majority of its tracer particles. We
    # don't use SinkTrackId as it can point to a subhalo which itself sinks at
    # the same snapshot. DescendantTrackId is computed after all sinking, and so
    # always points to a resolved subhalo.
    desc_track_id = np.where(survived, track_id, desc_track_id)

    # Find where each descendant appears in the next SOAP catalogue
    descendant_index = -1 * np.ones(track_id.shape[0], dtype=np.int32)
    has_desc = desc_track_id != -1
    descendant_index[has_desc] = psort.parallel_match(
        desc_track_id[has_desc], next_track_id, comm=comm
    )
    n_missing = comm.allreduce(np.sum(descendant_index[has_desc] == -1))
    if n_missing > 0:
        if comm_rank == 0:
            print(
                f"{n_missing} descendants are not resolved in the next catalogue",
                flush=True,
            )
        comm.Abort(1)

    return descendant_index, descendant_type


def spatial_sort(halo_cofp, halo_index, cellgrid, comm):
    """
    Sort the halos based on what cell they are in, then based
    on their catalogue index
    """
    # Convert to the same units as the cell size before dividing. The halo
    # centres can be in slightly different units (e.g. swift_mpc instead
    # of snap_length), and floor division with mixed units can put halos
    # which lie on a cell boundary in the wrong cell.
    cell_size = cellgrid.cell_size
    origin = cellgrid.cell_origin.to(cell_size.units).value
    if getattr(cellgrid, "zoom_in", False):
        box = cellgrid.boxsize.to(cell_size.units).value
        extent = cellgrid.grid_extent.to(cell_size.units).value
        grid_centre = origin + 0.5 * extent
        rel_c = (
            (halo_cofp.to(cell_size.units).value - grid_centre + 0.5 * box) % box
            - 0.5 * box
            + 0.5 * extent
        )
        cell_indices = np.floor(rel_c / cell_size.value).astype("int64")
    else:
        cell_indices = (halo_cofp.to(cell_size.units).value - origin) // cell_size.value
        cell_indices = cell_indices.astype("int64")
    assert cellgrid.dimension[0] >= cellgrid.dimension[1] >= cellgrid.dimension[2]
    # Assert that all halos are within the box
    if cell_indices.shape[0] > 0:
        assert np.min(cell_indices) >= 0
        for i_cell in range(3):
            assert np.max(cell_indices[:, i_cell]) < cellgrid.dimension[i_cell]
    # Sort first based on position, then on catalogue index
    sort_hash_dtype = [("cell_index", np.int64), ("catalogue_index", np.int64)]
    sort_hash = np.zeros(cell_indices.shape[0], dtype=sort_hash_dtype)
    sort_hash["cell_index"] += cell_indices[:, 0] * cellgrid.dimension[0] ** 2
    sort_hash["cell_index"] += cell_indices[:, 1] * cellgrid.dimension[1]
    sort_hash["cell_index"] += cell_indices[:, 2]
    sort_hash["catalogue_index"] = halo_index
    order = psort.parallel_sort(sort_hash, return_index=True, comm=comm)

    # Calculate local count of halos in each cell, and combine on rank 0
    local_cell_counts = np.bincount(
        sort_hash["cell_index"], minlength=cellgrid.nr_cells[0]
    ).astype("int64")
    assert local_cell_counts.shape[0] == np.prod(cellgrid.dimension)
    cell_counts = comm.reduce(local_cell_counts)

    return order, cell_counts


def write_named_columns(outfile, args, cellgrid, all_metadata):
    """
    Write SubgridScheme/NamedColumns metadata for properties that declare
    a `columns_from_snapshot` source (see property_table.Property)
    """
    # Skip if we want the old behaviour
    if args.skip_named_columns:
        return

    # Properties actually present in this output, keyed by basename, with
    # their output shape excluding the halo axis (e.g. (9,) or ()).
    present_props = {}
    for metadata in all_metadata:
        name, size = metadata[0], metadata[1]
        present_props[name.split("/")[-1]] = size

    # Of those, which declare a snapshot field to source column names from.
    wanted = {
        prop.name: prop.columns_from_snapshot
        for prop in PropertyTable.full_property_list.values()
        if prop.columns_from_snapshot is not None and prop.name in present_props
    }
    if not wanted:
        return

    snap_named_columns = {}
    snap_filename = cellgrid.snap_filename.format(file_nr=0)
    with h5py.File(snap_filename, "r") as snap_file:
        try:
            group = snap_file["SubgridScheme/NamedColumns"]
            snap_named_columns = {
                key: [x.decode("utf-8") for x in group[key][:]] for key in group.keys()
            }
        except KeyError:
            pass

    named_columns_group = outfile.require_group("SubgridScheme/NamedColumns")
    for prop_name, snap_field in wanted.items():
        columns = snap_named_columns.get(snap_field)
        expected_shape = present_props[prop_name]
        expected_len = expected_shape[0] if len(expected_shape) else 1
        if columns is None:
            print(
                f"named columns requested for {prop_name}, but "
                f"SubgridScheme/NamedColumns/{snap_field} was not found in "
                f"the input snapshot ({snap_filename}); skipping.",
                flush=True,
            )
            continue
        if len(columns) != expected_len:
            print(
                f"named columns for {prop_name} (from snapshot field "
                f"{snap_field}) have length {len(columns)}, but the property "
                f"has shape {expected_len}; skipping.",
                flush=True,
            )
            continue
        named_columns_group.create_dataset(
            prop_name, data=[c.encode("utf-8") for c in columns]
        )


def combine_chunks(
    args,
    cellgrid,
    halo_prop_list,
    scratch_file_format,
    ref_metadata,
    nr_chunks,
    comm_world,
    category_filter,
    recently_heated_gas_filter,
    cold_dense_gas_filter,
):
    """
    Combine the per-chunk output files into a single, sorted output
    """

    if nr_chunks == 0:
        # There are no halos, so there are no chunk files to read. We still
        # write a catalogue with all the datasets present, but with zero length.
        order = np.zeros(0, dtype=np.int64)
        cell_counts = np.zeros(cellgrid.nr_cells[0], dtype=np.int64)
    else:
        # Open the per-chunk scratch files
        scratch_file = phdf5.MultiFile(
            scratch_file_format, file_idx=range(nr_chunks), comm=comm_world
        )

        # Determine units of halo centres:
        # ref_metadata is a list of (name, dimensions, units, description) for each property.
        cofp_metadata = [rm for rm in ref_metadata if rm[0] == "InputHalos/HaloCentre"][
            0
        ]
        cofp_units = cofp_metadata[2]

        # Sort halos based on what cell their centre is in
        with MPITimer(
            "Establishing ordering of halos based on SWIFT cell structure", comm_world
        ):
            halo_cofp = scratch_file.read("InputHalos/HaloCentre") * cofp_units
            halo_index = scratch_file.read("InputHalos/HaloCatalogueIndex")
            order, cell_counts = spatial_sort(
                halo_cofp, halo_index, cellgrid, comm_world
            )

            # Free up some memory
            del halo_cofp
            del halo_index

    # Determine total number of halos
    total_nr_halos = comm_world.allreduce(len(order))

    # Handle derived (SOAP) quantities: these don't exist in the chunk
    # output but will be computed by combining other halo properties.
    soap_props = set()  # SOAP properties which will be calculated
    props_to_keep = set()  # Properties required from the chunk files
    if args.halo_format == "VR":
        # Subhalo rank
        if "BoundSubhalo/TotalMass" in [metadata[0] for metadata in ref_metadata]:
            soap_props.add("SOAP/SubhaloRankByBoundMass")
        props_to_keep.update(
            (
                "InputHalos/VR/ID",
                "BoundSubhalo/TotalMass",
                "InputHalos/VR/HostHaloID",
            )
        )
        # Host halo index
        soap_props.add("SOAP/HostHaloIndex")
        props_to_keep.update(("InputHalos/VR/ID", "InputHalos/VR/HostHaloID"))
    elif args.halo_format == "HBTplus":
        # Subhalo rank
        if "BoundSubhalo/TotalMass" in [metadata[0] for metadata in ref_metadata]:
            soap_props.add("SOAP/SubhaloRankByBoundMass")
        props_to_keep.update(
            (
                "InputHalos/HBTplus/HostFOFId",
                "BoundSubhalo/TotalMass",
                "InputHalos/HBTplus/TrackId",
            )
        )
        # Host halo index
        soap_props.add("SOAP/HostHaloIndex")
        props_to_keep.update(("InputHalos/HBTplus/HostFOFId", "InputHalos/IsCentral"))
        # Progenitor/Descendant SOAP index
        soap_props.update(
            ("SOAP/ProgenitorIndex", "SOAP/DescendantIndex", "SOAP/DescendantType")
        )
        props_to_keep.add("InputHalos/HBTplus/TrackId")

    # Also keep M200c for calculating reduced_snapshot flag
    if "reduced_snapshots" in args.calculations:
        for metadata in ref_metadata:
            if metadata[0] == "SO/200_crit/TotalMass":
                soap_props.add("SOAP/IncludedInReducedSnapshot")
                props_to_keep.add("SO/200_crit/TotalMass")
                break
        else:
            if comm_world.Get_rank() == 0:
                print("IncludedInReducedSnapshot is enabled, but M200c is missing")

    # Get metadata for derived quantities
    soap_metadata = []
    for key, prop in PropertyTable.full_property_list.items():
        if not key.startswith("SOAP/"):
            continue
        if not key in soap_props:
            continue
        name = prop.name
        size = prop.shape
        if size == 1:
            # Scalar quantity
            size = ()
        else:
            # Vector quantity
            size = (size,)
        dtype = prop.dtype
        unit = cellgrid.get_unit(prop.unit)
        description = prop.description
        physical = prop.output_physical
        a_exponent = prop.a_scale_exponent
        if not physical:
            unit = unit * cellgrid.get_unit("a") ** a_exponent
        soap_metadata.append(
            (name, size, unit, dtype, description, physical, a_exponent)
        )

    # Add metadata for FOF properties
    fof_metadata = []
    if (args.fof_group_filename != "") and (args.halo_format == "HBTplus"):
        fof_keys = ["Centres", "Masses", "Sizes"]
        if args.fof_radius_filename != "":
            fof_keys.append("Radii")
        for fofkey in fof_keys:
            prop = PropertyTable.full_property_list[f"FOF/{fofkey}"]
            name = f"InputHalos/{prop.name}"
            size = prop.shape
            if size == 1:
                # Scalar quantity
                size = ()
            else:
                # Vector quantity
                size = (size,)
            dtype = prop.dtype
            unit = cellgrid.get_unit(prop.unit)
            description = prop.description
            physical = prop.output_physical
            a_exponent = prop.a_scale_exponent
            if not physical:
                unit = unit * cellgrid.get_unit("a") ** a_exponent
            fof_metadata.append(
                (name, size, unit, dtype, description, physical, a_exponent)
            )

        # Keep the properties required for matching subhalos to FOFs
        props_to_keep.update(("InputHalos/HBTplus/HostFOFId", "InputHalos/IsCentral"))

    # First MPI rank sets up the output file
    with MPITimer("Creating output file", comm_world):
        output_file = sub_snapnum(args.output_file, args.snapshot_nr)
        if comm_world.Get_rank() == 0:
            # Set striping on the file
            lustre.setstripe(output_file)

            # Create the file
            outfile = h5py.File(output_file, "w")

            # Write parameters
            params = outfile.create_group("Parameters")
            params.attrs["swift_filename"] = args.swift_filename
            params.attrs["membership_filename"] = args.extra_input[-1]
            params.attrs["extra_input"] = args.extra_input[:-1]
            params.attrs["halo_basename"] = args.halo_basename
            params.attrs["halo_format"] = args.halo_format
            params.attrs["snapshot_nr"] = args.snapshot_nr
            params.attrs["centrals_only"] = 0 if args.centrals_only == False else 1
            calc_names = sorted([hp.name for hp in halo_prop_list])
            params.attrs["calculations"] = calc_names
            if recently_heated_gas_filter.initialised:
                recently_heated_gas_metadata = recently_heated_gas_filter.get_metadata()
                recently_heated_gas_params = params.create_group(
                    "RecentlyHeatedGasFilter"
                )
                for at, val in recently_heated_gas_metadata.items():
                    recently_heated_gas_params.attrs[at] = val
            if cold_dense_gas_filter.initialised:
                cold_dense_gas_params = params.create_group("ColdDenseGasFilter")
                for at, val in cold_dense_gas_filter.get_metadata().items():
                    cold_dense_gas_params.attrs[at] = val

            # Write code information
            code = outfile.create_group("Code")
            code.attrs["Code"] = "SOAP"
            code.attrs["git_hash"] = args.git_hash
            code.attrs["Date"] = time.strftime("%Y-%m-%d %H:%M:%S")

            # Copy swift metadata
            params = cellgrid.copy_swift_metadata(outfile)

            # Generate header
            header = outfile.create_group("Header")
            for attr in [
                "BoxSize",
                "Dimension",
                "NumPartTypes",
                "Redshift",
                "RunName",
                "Scale-factor",
                "Time",
            ]:
                header.attrs[attr] = cellgrid.swift_header_group[attr]
            if "ZoomIn" in cellgrid.swift_header_group:
                header.attrs["ZoomIn"] = cellgrid.swift_header_group["ZoomIn"]
            header.attrs["Code"] = "SOAP"
            header.attrs["Dimension"] = cellgrid.swift_header_group["Dimension"]
            header.attrs["NumFilesPerSnapshot"] = np.array([1], dtype="int32")
            header.attrs["NumSubhalos_ThisFile"] = np.array(
                [total_nr_halos], dtype="int32"
            )
            header.attrs["NumSubhalos_Total"] = np.array(
                [total_nr_halos], dtype="int32"
            )
            n_part_type = cellgrid.swift_header_group["NumPartTypes"][0]
            header.attrs["NumPart_ThisFile"] = np.zeros(n_part_type, dtype="int32")
            header.attrs["NumPart_Total"] = np.zeros(n_part_type, dtype="uint32")
            header.attrs["NumPart_Total_HighWord"] = np.zeros(
                n_part_type, dtype="uint32"
            )
            header.attrs["OutputType"] = "SOAP"
            snapshot_date = time.strftime("%H:%M:%S %Y-%m-%d GMT", time.gmtime())
            header.attrs["SnapshotDate"] = snapshot_date
            header.attrs["System"] = socket.gethostname()
            header.attrs["ThisFile"] = np.array([0], dtype="int32")

            # Write cosmology
            cosmo = outfile.create_group("Cosmology")
            for name, value in cellgrid.cosmology.items():
                cosmo.attrs[name] = [value]

            # Write units
            units = outfile.create_group("Units")
            for name, value in cellgrid.swift_units_group.items():
                units.attrs[name] = [value]

            # Write physical constants
            const = outfile.create_group("PhysicalConstants")
            const = const.create_group("CGS")
            for name, value in cellgrid.constants.items():
                const.attrs[name] = [value]

            # Write cell information
            cells = outfile.create_group("Cells")
            cells_metadata = cells.create_group("Meta-data")
            cells_metadata.attrs["dimension"] = cellgrid.dimension
            cells_metadata.attrs["nr_cells"] = cellgrid.nr_cells
            cell_size = cellgrid.cell_size.to("a*snap_length").value
            cells_metadata.attrs["size"] = cell_size
            if getattr(cellgrid, "zoom_in", False):
                cells_metadata.attrs["Origin"] = cellgrid.cell_origin.to(
                    "a*snap_length"
                ).value
            cells.create_dataset("Centres", data=cellgrid.cell_centres)
            cells.create_dataset("Counts/Subhalos", data=cell_counts)
            cells.create_dataset(
                "Files/Subhalos", data=np.zeros(cellgrid.nr_cells[0], dtype="int32")
            )
            cell_offsets = np.cumsum(cell_counts) - cell_counts
            cells.create_dataset("OffsetsInFile/Subhalos", data=cell_offsets)

            # Create datasets for all halo properties
            for metadata in ref_metadata + soap_metadata + fof_metadata:
                name, size, unit, dtype, description, physical, a_exponent = metadata
                if description == "No description available":
                    print(f"{name} not found in property table")
                    compression_metadata = {
                        "Lossy compression filter": "None",
                        "Is Compressed": False,
                    }
                    mask_metadata = category_filter.get_filter_metadata(None)
                elif description.startswith("Time taken in seconds") or name in [
                    "InputHalos/n_loop",
                    "InputHalos/n_process",
                ]:
                    # Timing information
                    compression_metadata = {
                        "Lossy compression filter": "None",
                        "Is Compressed": False,
                    }
                    mask_metadata = category_filter.get_filter_metadata(None)
                else:
                    compression_metadata = category_filter.get_compression_metadata(
                        name
                    )
                    mask_metadata = category_filter.get_filter_metadata_for_property(
                        name
                    )

                shape = (total_nr_halos,) + size
                dataset = outfile.create_dataset(
                    name, shape=shape, dtype=dtype, fillvalue=None
                )
                attrs = swift_units.attributes_from_units(unit, physical, a_exponent)
                attrs["Description"] = description
                attrs.update(mask_metadata)
                attrs.update(compression_metadata)
                for attr_name, attr_value in attrs.items():
                    dataset.attrs[attr_name] = attr_value

            # Write named-column metadata for properties that support it
            write_named_columns(
                outfile, args, cellgrid, ref_metadata + soap_metadata + fof_metadata
            )

            # Save the names of the groups containing the data
            subhalo_types = set()
            for metadata in ref_metadata + soap_metadata + fof_metadata:
                # Remove property name from full hdf5 path
                group_name = "/".join(metadata[0].split("/")[:-1])
                subhalo_types.add(group_name)
            header.attrs["SubhaloTypes"] = sorted(subhalo_types)

            # Save masks for each halo variation
            for halo_prop in halo_prop_list:
                for attr_name, attr_value in halo_prop.mask_metadata.items():
                    outfile[halo_prop.group_name].attrs[attr_name] = attr_value

            outfile.close()
    comm_world.barrier()

    # With no halos all the datasets have zero length, so we're done
    if total_nr_halos == 0:
        if comm_world.Get_rank() == 0:
            print(f"There are no halos, so {output_file} is an empty catalogue")
        return

    # Reopen the output file for writing by all ranks.
    outfile = parallel_io.open_collective(output_file, "r+", comm_world)
    props_kept = {}

    with MPITimer("Writing output properties", comm_world):
        # Loop over halo properties, a few at a time
        total_nr_props = len(ref_metadata)
        props_per_iteration = min(
            total_nr_props, 100
        )  # TODO: how to choose this number?
        for i1 in range(0, total_nr_props, props_per_iteration):
            i2 = min(i1 + props_per_iteration, total_nr_props)

            # Find the properties to reorder on this iteration
            names = [metadata[0] for metadata in ref_metadata[i1:i2]]

            # Read in and reorder the properties
            data = scratch_file.read(names)
            for name in names:
                data[name] = psort.fetch_elements(data[name], order, comm=comm_world)

            # Keep a reference to any arrays we'll need later
            for name in names:
                if name in props_to_keep:
                    props_kept[name] = data[name]

            # Write these properties to the output file
            for name in names:
                parallel_io.collective_write(
                    outfile, name, data[name], create_dataset=False, comm=comm_world
                )

            del data

    # Save the properties from the FOF catalogues
    if fof_metadata:
        # Extract units from FOF file
        if comm_world.Get_rank() == 0:
            with h5py.File(
                args.fof_group_filename.format(file_nr=0, snap_nr=args.snapshot_nr), "r"
            ) as fof_file:
                fof_reg = swift_units.unit_registry_from_snapshot(fof_file)
                fof_com_unit = swift_units.units_from_attributes(
                    dict(fof_file["Groups/Centres"].attrs), fof_reg
                )
                fof_mass_unit = swift_units.units_from_attributes(
                    dict(fof_file["Groups/Masses"].attrs), fof_reg
                )
        else:
            fof_reg = None
            fof_com_unit = None
            fof_mass_unit = None
        fof_reg, fof_com_unit, fof_mass_unit = comm_world.bcast(
            (fof_reg, fof_com_unit, fof_mass_unit)
        )

        # Open file in parallel
        pf = PartialFormatter()
        fof_filename = pf.format(
            args.fof_group_filename, snap_nr=args.snapshot_nr, file_nr=None
        )
        fof_file = phdf5.MultiFile(
            fof_filename,
            file_nr_attr=("Header", "NumFilesPerSnapshot"),
            comm=comm_world,
        )

        # Save data only for central halos which are not hostless
        keep = (props_kept["InputHalos/IsCentral"] == 1) & (
            props_kept["InputHalos/HBTplus/HostFOFId"] != -1
        )
        fof_ids = props_kept["InputHalos/HBTplus/HostFOFId"][keep]
        indices = psort.parallel_match(
            fof_ids, fof_file.read("Groups/GroupIDs"), comm=comm_world
        )
        # Assert that a FOF group has been found for all subhalos which should have one
        assert np.all(indices >= 0)

        fof_com = np.zeros((keep.shape[0], 3), dtype=np.float64)
        fof_com[keep] = psort.fetch_elements(
            fof_file.read("Groups/Centres"), indices, comm=comm_world
        )
        prop = PropertyTable.full_property_list[f"FOF/Centres"]
        soap_com_unit = cellgrid.get_unit(prop.unit)
        physical = prop.output_physical
        a_exponent = prop.a_scale_exponent
        if not physical:
            soap_com_unit = soap_com_unit * cellgrid.get_unit("a") ** a_exponent
        fof_com = (fof_com * fof_com_unit).to(soap_com_unit)
        parallel_io.collective_write(
            outfile,
            "InputHalos/FOF/Centres",
            fof_com,
            create_dataset=False,
            comm=comm_world,
        )

        fof_mass = np.zeros(keep.shape[0], dtype=np.float64)
        fof_mass[keep] = psort.fetch_elements(
            fof_file.read("Groups/Masses"), indices, comm=comm_world
        )
        prop = PropertyTable.full_property_list[f"FOF/Masses"]
        soap_mass_unit = cellgrid.get_unit(prop.unit)
        physical = prop.output_physical
        a_exponent = prop.a_scale_exponent
        if not physical:
            soap_mass_unit = soap_mass_unit * cellgrid.get_unit("a") ** a_exponent
        fof_mass = (fof_mass * fof_mass_unit).to(soap_mass_unit)
        parallel_io.collective_write(
            outfile,
            "InputHalos/FOF/Masses",
            fof_mass,
            create_dataset=False,
            comm=comm_world,
        )

        fof_size = np.zeros(keep.shape[0], dtype=np.int64)
        fof_size[keep] = psort.fetch_elements(
            fof_file.read("Groups/Sizes"), indices, comm=comm_world
        )
        parallel_io.collective_write(
            outfile,
            "InputHalos/FOF/Sizes",
            fof_size,
            create_dataset=False,
            comm=comm_world,
        )

        # Handle radius differently since SWIFT did not always output radius
        # Assumes the FOF radii files are the same order as the other FOFs
        read_radii = "InputHalos/FOF/Radii" in [m[0] for m in fof_metadata]
        if read_radii:
            # Open file in parallel
            pf = PartialFormatter()
            fof_filename = pf.format(
                args.fof_radius_filename, snap_nr=args.snapshot_nr, file_nr=None
            )
            fof_file = phdf5.MultiFile(
                fof_filename,
                file_nr_attr=("Header", "NumFilesPerSnapshot"),
                comm=comm_world,
            )

            fof_radii = np.zeros(keep.shape[0], dtype=np.float32)
            fof_radii[keep] = psort.fetch_elements(
                fof_file.read("Groups/Radii"), indices, comm=comm_world
            )
            prop = PropertyTable.full_property_list[f"FOF/Radii"]
            soap_radii_unit = cellgrid.get_unit(prop.unit)
            physical = prop.output_physical
            a_exponent = prop.a_scale_exponent
            if not physical:
                soap_radii_unit = soap_radii_unit * cellgrid.get_unit("a") ** a_exponent
            fof_radii = (fof_radii * fof_com_unit).to(soap_radii_unit)
            parallel_io.collective_write(
                outfile,
                "InputHalos/FOF/Radii",
                fof_radii,
                create_dataset=False,
                comm=comm_world,
            )
        else:
            if comm_world.Get_rank() == 0:
                print("Groups/Radii not found in FOF files")

    # Calculate the index in the SOAP output of the host field halo (VR) or the central subhalo of the host FOF group (HBTplus)
    if "SOAP/HostHaloIndex" in soap_props:
        with MPITimer("Calculate and write host index of each satellite", comm_world):
            if args.halo_format == "VR":
                # We don't need to worry about hostless halos for VR
                host_ids = props_kept["InputHalos/VR/HostHaloID"].copy()
                cen_mask = host_ids == -1
                host_ids[cen_mask] = props_kept["InputHalos/VR/ID"][cen_mask]
                # If we run on an incomplete catalogue (e.g. for testing)
                # some satellites might point to themselves
                host_halo_index = psort.parallel_match(
                    host_ids, props_kept["InputHalos/VR/ID"], comm=comm_world
                )
            elif args.halo_format == "HBTplus":
                host_fof_id = props_kept["InputHalos/HBTplus/HostFOFId"]
                # Create array where FOF IDs are only set for centrals
                # so that we can match to it
                cen_fof_id = host_fof_id.copy()
                sat_mask = props_kept["InputHalos/IsCentral"] == 0
                cen_fof_id[sat_mask] = -1
                # We don't want to set HostHaloIndex for hostless halos
                has_host_mask = host_fof_id != -1
                host_ids = host_fof_id[has_host_mask]
                # If we run on an incomplete catalogue (e.g. for testing)
                # some satellites might point to themselves
                indices = psort.parallel_match(host_ids, cen_fof_id, comm=comm_world)
                host_halo_index = -1 * np.ones(sat_mask.shape[0], dtype=np.int64)
                host_halo_index[has_host_mask] = indices

            parallel_io.collective_write(
                outfile,
                "SOAP/HostHaloIndex",
                host_halo_index,
                create_dataset=False,
                comm=comm_world,
            )
    else:
        if comm_world.Get_rank() == 0:
            print("Not calculating host halo index")

    # Write out subhalo ranking by mass within host halos, if we have all the required quantities.
    if "SOAP/SubhaloRankByBoundMass" in soap_props:
        with MPITimer("Calculate and write subhalo ranking by mass", comm_world):
            if args.halo_format == "VR":
                # Set field halos to be their own host (VR sets hostid=-1 in this case)
                field = props_kept["InputHalos/VR/HostHaloID"] < 0
                host_id = props_kept[
                    "InputHalos/VR/HostHaloID"
                ].copy()  # avoid modifying input
                host_id[field] = props_kept["InputHalos/VR/ID"][field]
            elif args.halo_format == "HBTplus":
                # Set hostless halos to have a unique FOF group by using -TrackId
                hostless = props_kept["InputHalos/HBTplus/HostFOFId"] < 0
                host_id = props_kept["InputHalos/HBTplus/HostFOFId"].copy()
                host_id[hostless] = -props_kept["InputHalos/HBTplus/TrackId"][hostless]
            subhalo_rank = compute_subhalo_rank(
                host_id, props_kept["BoundSubhalo/TotalMass"], comm_world
            )
            parallel_io.collective_write(
                outfile,
                "SOAP/SubhaloRankByBoundMass",
                subhalo_rank,
                create_dataset=False,
                comm=comm_world,
            )
    else:
        if comm_world.Get_rank() == 0:
            print("Not calculating subhalo ranking by mass")

    # Determine which objects should be saved in the reduced snapshot files
    if "SOAP/IncludedInReducedSnapshot" in soap_props:
        with MPITimer("Calculate and write reduced snapshot membership", comm_world):
            # Load parameters. We create mass bins with the lower limit of the smallest mass bin
            # given by "min_halo_mass". The size of the bins is set by "halo_bin_size_dex".
            # For each bin we keep at most "halos_per_bin" objects.
            halos_per_bin = int(args.calculations["reduced_snapshots"]["halos_per_bin"])
            halo_bin_size = float(
                args.calculations["reduced_snapshots"]["halo_bin_size_dex"]
            )
            min_mass = np.log10(
                float(args.calculations["reduced_snapshots"]["min_halo_mass"])
            )

            # Load masses and convert to Msun
            mass_metadata = [
                metadata
                for metadata in ref_metadata
                if metadata[0] == "SO/200_crit/TotalMass"
            ]
            mass_unit = cellgrid.get_unit(mass_metadata[0][2])
            mass = (props_kept["SO/200_crit/TotalMass"] * mass_unit).to("Msun").value

            # Determine mass bins
            local_max_mass = np.max(mass) if mass.shape[0] else 0
            max_mass = comm_world.allreduce(local_max_mass, MPI.MAX)
            max_mass = np.log10(max_mass) + halo_bin_size
            bins = 10 ** np.arange(min_mass, max_mass, halo_bin_size)

            # Determine how many halos each rank should keep
            np.random.seed(0)
            n_halo_local, _ = np.histogram(mass, bins=bins)
            n_halo = np.array(comm_world.gather(n_halo_local))
            if comm_world.Get_rank() == 0:
                n_keep = n_halo.copy()
                n_halo_total = np.sum(n_halo, axis=0)
                for i_bin in range(bins.shape[0] - 1):
                    # Keep all halos in this bin
                    if n_halo_total[i_bin] <= halos_per_bin:
                        continue
                    # Add halos to a random rank until we have enough
                    n_keep[:, i_bin] = 0
                    p_keep = n_halo[:, i_bin] / n_halo_total[i_bin]
                    while np.sum(n_keep[:, i_bin]) < halos_per_bin:
                        i_rank = np.random.choice(comm_world.Get_size(), p=p_keep)
                        if n_keep[i_rank, i_bin] < n_halo[i_rank, i_bin]:
                            n_keep[i_rank, i_bin] += 1
            else:
                n_keep = None
            n_keep = comm_world.bcast(n_keep)[comm_world.Get_rank()]

            # Each rank determines which halos to keep
            reduced_snapshot = np.zeros(order.shape[0], dtype=np.int32)
            for i_bin in range(bins.shape[0] - 1):
                mask = (bins[i_bin] <= mass) & (mass < bins[i_bin + 1])
                idx = np.where(mask)[0]
                assert n_keep[i_bin] <= np.sum(mask)
                keep_idx = np.random.choice(idx, size=n_keep[i_bin], replace=False)
                reduced_snapshot[keep_idx] = 1
            parallel_io.collective_write(
                outfile,
                "SOAP/IncludedInReducedSnapshot",
                reduced_snapshot,
                create_dataset=False,
                comm=comm_world,
            )
    else:
        if comm_world.Get_rank() == 0:
            print("Not calculating reduced snapshot membership")

    if "SOAP/ProgenitorIndex" in soap_props:
        assert "SOAP/DescendantIndex" in soap_props
        assert "SOAP/DescendantType" in soap_props
        assert args.halo_format in ["HBTplus"]

        for name, snap_nr in [
            ("Progenitor", args.snapshot_nr - 1),
            ("Descendant", args.snapshot_nr + 1),
        ]:

            # Set the default value
            prev_index = -1 * np.ones(order.shape[0], dtype=np.int32)
            descendant_type = -1 * np.ones(order.shape[0], dtype=np.int32)

            # Check if the previous/next HBT catalogue is available
            prev_basename = args.halo_basename.format(snap_nr=snap_nr)
            if comm_world.Get_rank() == 0:
                # Check for sorted and unsorted catalogues
                prev_filename = prev_basename + ".0.hdf5"
                if os.path.exists(prev_basename) or os.path.exists(prev_filename):
                    calculate_prev_index = True
                else:
                    print(f"Can't find halo catalogues for calculating {name}Index")
                    calculate_prev_index = False
            else:
                calculate_prev_index = None
            calculate_prev_index = comm_world.bcast(calculate_prev_index)

            if calculate_prev_index:
                track_id = props_kept["InputHalos/HBTplus/TrackId"]

                # Load data from previous/next halo catalogue and sort it
                # This assumes the metadata in the previous/next snapshot
                # is the same as in the current snapshot
                # For descendants we also need orphans and merger information
                is_descendant = name == "Descendant"
                prev_data = read_hbtplus.read_hbtplus_catalogue(
                    comm_world,
                    prev_basename,
                    cellgrid.a_unit,
                    cellgrid.snap_unit_registry,
                    cellgrid.boxsize,
                    keep_orphans=is_descendant,
                    index_by_track_id=args.index_by_track_id,
                    read_descendant_info=is_descendant,
                )
                # Only resolved subhalos are present in the SOAP catalogues
                resolved = prev_data["nr_bound_part"] > 0
                prev_order, _ = spatial_sort(
                    prev_data["cofp"][resolved],
                    prev_data["index"][resolved],
                    cellgrid,
                    comm_world,
                )
                prev_track_id = psort.fetch_elements(
                    prev_data["TrackId"][resolved], prev_order, comm=comm_world
                )
                if name == "Progenitor":
                    # Find where each TrackId appears in the previous snapshot
                    prev_index = psort.parallel_match(
                        track_id, prev_track_id, comm=comm_world
                    )
                else:
                    prev_index, descendant_type = compute_descendant_index(
                        track_id, prev_data, prev_track_id, comm_world
                    )

            parallel_io.collective_write(
                outfile,
                f"SOAP/{name}Index",
                prev_index,
                create_dataset=False,
                comm=comm_world,
            )
            if name == "Descendant":
                parallel_io.collective_write(
                    outfile,
                    "SOAP/DescendantType",
                    descendant_type,
                    create_dataset=False,
                    comm=comm_world,
                )

    # Done.
    parallel_io.close_collective(outfile, comm_world)
