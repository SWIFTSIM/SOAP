#!/bin/env python

import os
import time
import socket

import h5py
import numpy as np
from mpi4py import MPI
import virgo.mpi.parallel_hdf5 as phdf5
import virgo.mpi.parallel_sort as psort
from virgo.util.partial_formatter import PartialFormatter

from SOAP.core import combine_args, swift_units
from SOAP.core.parameter_file import halo_finder_warnings
from SOAP.catalogue_readers import read_vr
from SOAP.catalogue_readers import read_hbtplus
from SOAP.catalogue_readers import read_subfind
from SOAP.catalogue_readers import read_rockstar
from SOAP.catalogue_readers import read_swift_fof

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()
comm_size = comm.Get_size()

# Attributes which are copied from the snapshot header to the membership
# file header
SNAPSHOT_HEADER_ATTRS = (
    "BoxSize",
    "Dimension",
    "NumFilesPerSnapshot",
    "NumPartTypes",
    "NumPart_ThisFile",
    "NumPart_Total",
    "NumPart_Total_HighWord",
    "Redshift",
    "RunName",
    "Scale-factor",
)


def membership_header_metadata(
    halo_basename, halo_format, snap_nr, swift_filename, fof_filename
):
    """
    Return the SOAP specific attributes for the membership file header
    """
    return {
        "Code": "SOAP",
        "OutputType": "Membership",
        "SnapshotDate": time.strftime("%H:%M:%S %Y-%m-%d GMT", time.gmtime()),
        "System": socket.gethostname(),
        "halo_basename": halo_basename,
        "halo_format": halo_format,
        "snapshot_nr": snap_nr,
        "swift_filename": swift_filename,
        "fof_filename": fof_filename,
    }


def membership_dataset_attrs():
    """
    Return the attributes for each dataset in the membership files. The unit
    attributes for SpecificPotentialEnergies depend on the snapshot units, so
    they must be added separately
    """
    unit_attrs = {
        "Conversion factor to CGS (not including cosmological corrections)": [1.0],
        "Conversion factor to physical CGS (including cosmological corrections)": [1.0],
        "U_I exponent": [0.0],
        "U_L exponent": [0.0],
        "U_M exponent": [0.0],
        "U_t exponent": [0.0],
        "U_T exponent": [0.0],
        "a-scale exponent": [0.0],
        "h-scale exponent": [0.0],
        "Property can be converted to comoving": [0],
        "Value stored as physical": [1],
    }
    attrs = {
        "GroupNr_bound": {
            "Description": "Index of halo in which this particle is a bound member, or -1 if none"
        },
        "Rank_bound": {
            "Description": "Ranking by binding energy of the bound particles (first in halo=0), or -1 if not bound"
        },
        "SpecificPotentialEnergies": {
            "Description": "Specific potential energy of the bound particles"
        },
        "FOFGroupIDs": {
            "Description": "Friends-Of-Friends ID of the group in which this particle is a member, of -1 if none"
        },
    }
    attrs["GroupNr_bound"].update(unit_attrs)
    attrs["Rank_bound"].update(unit_attrs)
    attrs["FOFGroupIDs"].update(unit_attrs)
    return attrs


def process_particle_type(
    ptype,
    snap_file,
    ids_bound,
    grnr_bound,
    rank_bound,
    potential_energies,
    fof_ptypes,
    fof_file,
    create_file,
    output_filename,
    reverse_match=False,
):
    """
    Compute group membership for one particle type
    """
    if comm_rank == 0:
        print("Calculating group membership for type", ptype)
    swift_ids = snap_file.read(("ParticleIDs",), ptype)["ParticleIDs"]

    # Report memory load
    nr_parts_local = len(swift_ids)
    max_nr_parts_local = comm.allreduce(nr_parts_local, op=MPI.MAX)
    min_nr_parts_local = comm.allreduce(nr_parts_local, op=MPI.MIN)
    if comm_rank == 0:
        print(
            f"  Number of snapshot particle IDs per rank min={min_nr_parts_local}, max={max_nr_parts_local}"
        )

    # Look up FoF group membership of the particles
    if ptype in fof_ptypes:
        if comm_rank == 0:
            print("  Matching FOF catalogue to snapshot")
        fof_particle_ids = fof_file.read(("ParticleIDs",), ptype)["ParticleIDs"]
        fof_group_ids = fof_file.read(("FOFGroupIDs",), ptype)["FOFGroupIDs"]
        ptr = psort.parallel_match(swift_ids, fof_particle_ids)
        del fof_particle_ids
        swift_fof_group_ids = psort.fetch_elements(fof_group_ids, ptr)
        del fof_group_ids
        del ptr

    if comm_rank == 0:
        print("  Matching SWIFT particle IDs to bound IDs")
    if not reverse_match:
        ptr = psort.parallel_match(swift_ids, ids_bound)
    elif ptype == "PartType6":  # Neutrinos are never bound
        ptr = -np.ones(len(ids_bound), dtype=psort.index_dtype)
    else:
        ptr = psort.parallel_match(ids_bound, swift_ids)
    matched = ptr >= 0

    def assign(values, fill, op):
        # Map values of the bound particles onto the SWIFT particles
        result = np.full(len(swift_ids), fill, dtype=values.dtype)
        if reverse_match:  # Each particle is bound to at most one halo
            psort.reduce_elements(result, np.asarray(values[matched]), ptr[matched], op)
        else:
            result[matched] = psort.fetch_elements(values, ptr[matched])
        return result

    if comm_rank == 0:
        print("  Assigning bound group membership to SWIFT particles")
    swift_grnr_bound = assign(grnr_bound, -1, np.maximum)

    if rank_bound is not None:
        if comm_rank == 0:
            print("  Assigning rank by binding energy to SWIFT particles")
        swift_rank_bound = assign(rank_bound, -1, np.maximum)

    if potential_energies is not None:
        if comm_rank == 0:
            print("  Assigning potential energy to SWIFT particles")
        if potential_energies.shape[0] > 0:
            assert np.max(potential_energies) <= 0
        swift_potential_energies = assign(potential_energies, 0, np.minimum)

    del ptr
    del matched

    # Determine if we need to create a new output file set
    if create_file:
        mode = "w"
    else:
        mode = "r+"

    # Set up dataset attributes
    attrs = membership_dataset_attrs()

    # Write these particles out with the same layout as the input snapshot
    if comm_rank == 0:
        print("  Writing out group membership of SWIFT particles")
    elements_per_file = snap_file.get_elements_per_file("ParticleIDs", group=ptype)
    output = {"GroupNr_bound": swift_grnr_bound}
    if rank_bound is not None:
        output["Rank_bound"] = swift_rank_bound
    if potential_energies is not None:
        unit_attrs = swift_units.attributes_from_units(
            potential_energies.units, True, None
        )
        attrs["SpecificPotentialEnergies"].update(unit_attrs)
        output["SpecificPotentialEnergies"] = swift_potential_energies
    if ptype in fof_ptypes:
        output["FOFGroupIDs"] = swift_fof_group_ids
    snap_file.write(
        output,
        elements_per_file,
        filenames=output_filename,
        mode=mode,
        group=ptype,
        attrs=attrs,
    )


def compute_membership(args):
    """
    Compute group membership. args is the dict of combined command line and
    config file parameters returned by combine_args.combine_arguments
    """

    # Extract parameters we need
    snap_nr = args["Parameters"]["snap_nr"]
    fof_filename = args["GroupMembership"].get("fof_ids_filename", "")
    swift_filename = args["Snapshots"]["filename"]
    halo_format = args["HaloFinder"]["type"]
    halo_basename = args["HaloFinder"]["filename"]
    read_potential_energies = args["HaloFinder"].get("read_potential_energies", False)
    index_by_track_id = args["HaloFinder"].get("index_by_track_id", False)
    output_filename = args["GroupMembership"]["filename"]
    reverse_match = args["Parameters"].get("reverse_match", False)

    if comm_rank == 0:
        print(f"Input snapshot is {swift_filename}")
        print(f"Halo basename is {halo_basename}")
        print(f"Snapshot number is {snap_nr}")
        for warning in halo_finder_warnings(args["HaloFinder"]):
            print(warning)

    # Substitute in the snapshot number where necessary
    pf = PartialFormatter()
    swift_filename = pf.format(swift_filename, snap_nr=snap_nr, file_nr=None)
    fof_filename = pf.format(fof_filename, snap_nr=snap_nr, file_nr=None)
    halo_basename = pf.format(halo_basename, snap_nr=snap_nr, file_nr=None)
    output_filename = pf.format(output_filename, snap_nr=snap_nr, file_nr=None)

    # Check both swift and output filenames are (not) chunk files
    if "file_nr" in swift_filename:
        assert "file_nr" in output_filename, "Membership filenames require {file_nr}"
    else:
        assert (
            "file_nr" not in output_filename
        ), "Membership filenames shouldn't have {file_nr}"

    # Ensure output dir exists
    if comm_rank == 0:
        try:
            os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        except OSError as e:
            print(f"Error creating output directory: {e}", flush=True)
            comm.Abort(1)
    comm.barrier()

    # Find group number for each particle ID in the halo finder output
    if halo_format == "VR":
        # Read VELOCIraptor output
        (
            total_nr_halos,
            ids_bound,
            grnr_bound,
            rank_bound,
        ) = read_vr.read_vr_groupnr(halo_basename)
        potential_energies = None
    elif halo_format == "HBTplus":
        # Read HBTplus output
        if read_potential_energies:
            if comm_rank == 0:
                with h5py.File(swift_filename.format(file_nr=0), "r") as file:
                    registry = swift_units.unit_registry_from_snapshot(file)
            else:
                registry = None
            registry = comm.bcast(registry)
            total_nr_halos, ids_bound, grnr_bound, rank_bound, potential_energies = (
                read_hbtplus.read_hbtplus_groupnr(
                    halo_basename,
                    read_potential_energies=True,
                    registry=registry,
                    index_by_track_id=index_by_track_id,
                )
            )
        else:
            if comm_rank == 0:
                print("Not reading in potential energies")
            total_nr_halos, ids_bound, grnr_bound, rank_bound = (
                read_hbtplus.read_hbtplus_groupnr(
                    halo_basename,
                    index_by_track_id=index_by_track_id,
                )
            )
            potential_energies = None

    elif halo_format == "Subfind":
        # Read Gadget-4 subfind output
        total_nr_halos, ids_bound, grnr_bound = read_subfind.read_gadget4_groupnr(
            halo_basename
        )
        rank_bound = None
        potential_energies = None
    elif halo_format == "Rockstar":
        # Read Rockstar output
        total_nr_halos, ids_bound, grnr_bound = read_rockstar.read_rockstar_groupnr(
            halo_basename
        )
        rank_bound = None
        potential_energies = None
    elif halo_format == "FOF":
        # Read FOFGroupIDs from the snapshot, or from the separate FOF
        # files if they have been passed
        fof_ids_source = fof_filename if fof_filename != "" else swift_filename
        total_nr_halos, ids_bound, grnr_bound = read_swift_fof.read_swift_fof_groupnr(
            fof_ids_source
        )
        rank_bound = None
        potential_energies = None
    else:
        raise RuntimeError(f"Unrecognised halo finder name: {halo_format}")

    # Report memory load
    nr_parts_local = len(ids_bound)
    max_nr_parts_local = comm.allreduce(nr_parts_local, op=MPI.MAX)
    min_nr_parts_local = comm.allreduce(nr_parts_local, op=MPI.MIN)
    if comm_rank == 0:
        print(
            f"Number of group particle IDs per rank min={min_nr_parts_local}, max={max_nr_parts_local}"
        )

        # Read snapshot attributes
        header = {}
        ptypes = []
        with h5py.File(swift_filename.format(file_nr=0), "r") as infile:
            # Determine SWIFT particle types which exist in the snapshot
            nr_types = infile["Header"].attrs["NumPartTypes"][0]
            for i in range(nr_types):
                if f"PartType{i}" in infile:
                    ptypes.append(f"PartType{i}")

            for attr in SNAPSHOT_HEADER_ATTRS:
                header[attr] = infile["Header"].attrs[attr]

        header.update(
            membership_header_metadata(
                halo_basename, halo_format, snap_nr, swift_filename, fof_filename
            )
        )
    else:
        ptypes = None
        header = None
    ptypes = comm.bcast(ptypes)
    header = comm.bcast(header)

    # Open the snapshot
    snap_file = phdf5.MultiFile(
        swift_filename, file_nr_attr=("Header", "NumFilesPerSnapshot")
    )

    # Read in FOF file information if a separate file has been passed
    fof_ptypes = []
    fof_file = None
    if fof_filename != "":
        # Determine particle types which exist in the FOF file
        if comm_rank == 0:
            with h5py.File(fof_filename.format(file_nr=0), "r") as infile:
                nr_types = infile["Header"].attrs["NumPartTypes"][0]
                for i in range(nr_types):
                    if f"PartType{i}" in infile:
                        fof_ptypes.append(f"PartType{i}")
        fof_ptypes = comm.bcast(fof_ptypes)

        # Open the FOF file
        fof_file = phdf5.MultiFile(
            fof_filename, file_nr_attr=("Header", "NumFilesPerSnapshot")
        )

    # Loop over particle types
    create_file = True
    for ptype in ptypes:
        process_particle_type(
            ptype,
            snap_file,
            ids_bound,
            grnr_bound,
            rank_bound,
            potential_energies,
            fof_ptypes,
            fof_file,
            create_file,
            output_filename,
            reverse_match,
        )
        create_file = False
    comm.barrier()

    # Write header
    n_files = header["NumFilesPerSnapshot"][0]
    files_on_rank = phdf5.assign_files(n_files, comm_size)
    first_file = np.cumsum(files_on_rank) - files_on_rank
    for file_nr in range(
        first_file[comm_rank], first_file[comm_rank] + files_on_rank[comm_rank]
    ):
        # The number of particles is different for each file
        with h5py.File(swift_filename.format(file_nr=file_nr), "r") as infile:
            header["NumPart_ThisFile"] = infile["Header"].attrs["NumPart_ThisFile"]
        with h5py.File(output_filename.format(file_nr=file_nr), "r+") as infile:
            group = infile.create_group("Header")
            for k, v in header.items():
                group.attrs[k] = v

    comm.barrier()
    if comm_rank == 0:
        print("Done.")


if __name__ == "__main__":
    # Read parameters from command line and config file
    from virgo.mpi.util import MPIArgumentParser

    parser = MPIArgumentParser(
        comm=comm, description="Compute particle group membership in SWIFT snapshots."
    )
    parser.add_argument(
        "config_file", type=str, help="Name of the yaml configuration file"
    )
    parser.add_argument(
        "--sim-name", type=str, help="Name of the simulation to process"
    )
    parser.add_argument("--snap-nr", type=int, help="Snapshot number to process")
    parser.add_argument(
        "--reverse-match",
        action="store_true",
        help=(
            "Match bound particle IDs to snapshot IDs instead of the other way "
            "round. The default can run out of memory when there are few bound "
            "particles (e.g. early snapshots), since the snapshot IDs are then "
            "sent to only a few ranks. Reversing gives better load balance, "
            "but is slower as it requires sorting all the snapshot IDs."
        ),
    )
    args = parser.parse_args()
    args = combine_args.combine_arguments(args, args.config_file)
    compute_membership(args)
