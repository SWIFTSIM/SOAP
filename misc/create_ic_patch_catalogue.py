#!/bin/env python

"""
create_ic_patch_catalogue.py

This script takes the particles which are bound to each halo in a reference
snapshot (e.g. z=0), and finds the same particles in a target snapshot (e.g.
the initial conditions). It writes out:

  - Membership files for the target snapshot, where GroupNr_bound of each
    particle is the index of the halo it is bound to in the reference
    snapshot (InputHalos/HaloCatalogueIndex in the reference SOAP catalogue),
    or -1 if it is not bound to a halo.

  - A catalogue in the SWIFT FOF format, with one entry for each region of the
    target snapshot occupied by the particles of a reference halo (the
    "patch"). GroupIDs is the reference halo index, Centres is the centre of
    mass of the patch, Radii is the distance from the centre to the furthest
    particle, and Sizes and Masses are the number and total mass of the
    particles.

SOAP can then be run on the target snapshot using these files, with
"HaloFinder/type: FOF", to compute the BoundSubhalo properties of the patches
(but note that the particles in a patch are not bound to each other; this
is just to make use of the existing SOAP infrastructure).

Only the particle types passed with --ptypes are used. Particles of other
types have GroupNr_bound=-1 in the output membership files. Particles must
have the same type in both snapshots, so only dark matter (PartType1) should
be used for hydro runs (gas particles can turn into stars or black holes).

Usage:

  mpirun -- python create_ic_patch_catalogue.py \\
      --reference-snapshot=REF_SNAPSHOT \\
      --reference-membership=REF_MEMBERSHIP \\
      --target-snapshot=TARGET_SNAPSHOT \\
      --output-membership=OUTPUT_MEMBERSHIP \\
      --output-catalogue=OUTPUT_CATALOGUE

where the snapshot and membership filenames are format strings in which
{file_nr} is replaced by the file number, e.g.

  --reference-snapshot=snapshots/colibre_0127/colibre_0127.{file_nr}.hdf5

The output membership files must contain {file_nr} if the target snapshot is
split over multiple files. OUTPUT_CATALOGUE is the name of a single HDF5 file.

The output includes every reference halo with particles of the selected
types. To compute properties for only some of the patches, pass the
--halo-indices-file argument to SOAP when running on the target snapshot.

When running SOAP on the patches, the parameter file should contain:

  HaloFinder:
    type: FOF
    filename: OUTPUT_CATALOGUE
  GroupMembership:
    filename: OUTPUT_MEMBERSHIP
  SubhaloProperties:
    properties:
      # List the required BoundSubhalo properties here
  calculations:
    calculate_missing_properties: false

and SOAP should be run with --dmo if only PartType1 was used. Only
BoundSubhalo properties should be computed. The other halo types (SO,
apertures, etc.) are not meaningful for the patches, so they should all be
disabled.

For a full list of optional arguments run:
  python create_ic_patch_catalogue.py -h
"""

import os
import time

from mpi4py import MPI

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()
comm_size = comm.Get_size()

import h5py
import numpy as np

import virgo.mpi.parallel_hdf5 as phdf5
import virgo.mpi.parallel_sort as psort
from virgo.mpi.gather_array import gather_array

from SOAP.core.dataset_names import mass_dataset
from SOAP.group_membership import SNAPSHOT_HEADER_ATTRS, membership_dataset_attrs

# Groups copied from the target snapshot to the output catalogue, so that it
# contains the same unit and cosmology information as a SWIFT FOF catalogue
COPY_GROUPS = ("Cosmology", "Units", "InternalCodeUnits", "PhysicalConstants")


def message(s):
    if comm_rank == 0:
        print(s, flush=True)


def abort(s):
    """
    Print a message and abort. Must only be called on rank 0, or on all ranks
    """
    if comm_rank == 0:
        print(f"ERROR: {s}", flush=True)
    comm.Abort(1)


def periodic_wrap(dx, boxsize):
    """
    Wrap the separations dx into the range [-boxsize/2, boxsize/2)
    """
    return ((dx + 0.5 * boxsize) % boxsize) - 0.5 * boxsize


def read_header(filename):
    """
    Read the header attributes and the names of the particle types which
    exist in the first file of a snapshot (or membership file set).
    """
    with h5py.File(filename.format(file_nr=0), "r") as infile:
        header = dict(infile["Header"].attrs)
        nr_types = header["NumPartTypes"][0]
        ptypes = [f"PartType{i}" for i in range(nr_types) if f"PartType{i}" in infile]
    return header, ptypes


def match_particles(ptype, ref_snap, ref_memb, target_snap):
    """
    For each particle of type ptype in the target snapshot, find the index of
    the halo it is bound to in the reference snapshot (or -1 if none).

    Returns the group index of every target particle (in the target snapshot
    order), and the positions, masses, and group indexes of the target
    particles which are bound to a halo.
    """

    # Read the reference particle IDs and the halo they are bound to. The
    # membership files have the same layout as the snapshot, so both are
    # distributed between ranks in the same way.
    ref_ids = ref_snap.read(("ParticleIDs",), ptype)["ParticleIDs"]
    ref_grnr = ref_memb.read(("GroupNr_bound",), ptype)["GroupNr_bound"]
    if comm.allreduce(ref_ids.shape[0] != ref_grnr.shape[0], op=MPI.LOR):
        abort(f"Reference snapshot and membership files differ for {ptype}")

    # Only keep particles which are bound to a halo
    keep = ref_grnr >= 0
    ref_ids = ref_ids[keep]
    ref_grnr = ref_grnr[keep].astype(np.int64)
    del keep
    nr_bound = comm.allreduce(ref_ids.shape[0])
    message(f"  Number of bound particles in reference snapshot: {nr_bound}")

    # Read the target particle IDs. The positions and masses are read after
    # the matching, so they are not in memory at the same time as the
    # buffers used for matching.
    target_ids = target_snap.read(("ParticleIDs",), ptype)["ParticleIDs"]

    # Find each target particle in the reference particles
    message(f"  Matching particle IDs")
    ptr = psort.parallel_match(target_ids, ref_ids, comm=comm)
    del target_ids
    matched = ptr >= 0
    target_grnr = -np.ones(ptr.shape[0], dtype=np.int64)
    target_grnr[matched] = psort.fetch_elements(ref_grnr, ptr[matched], comm=comm)
    del ptr, ref_ids, ref_grnr

    # Every bound particle should exist in the target snapshot
    nr_matched = comm.allreduce(np.sum(matched))
    if nr_matched != nr_bound:
        abort(
            f"Only found {nr_matched} of {nr_bound} bound {ptype} particles "
            "in the target snapshot"
        )

    # Read the positions and masses of the target particles, and keep the ones
    # which are bound to a halo. MultiFile.read() distributes the particles
    # between ranks in the same way as when reading the IDs above, provided
    # the datasets have the same length in every file, which is checked here.
    def read_matched(name):
        arr = target_snap.read((name,), ptype)[name]
        bad = arr is None or arr.shape[0] != matched.shape[0]
        if comm.allreduce(bad, op=MPI.LOR):
            abort(f"{ptype}/{name} is missing or differs in length from ParticleIDs")
        return arr[matched]

    pos = read_matched("Coordinates")
    mass = read_matched(mass_dataset(ptype))
    grnr = target_grnr[matched]
    return target_grnr, pos, mass, grnr


def exchange_particles(particles, dest_rank):
    """
    Send each particle to the rank given by dest_rank. particles is a dict of
    arrays with one element (or row) per particle. The arrays are removed from
    the dict as they are sent, to limit memory use. Returns a dict of the
    arrays received by this rank.
    """
    order = np.argsort(dest_rank)
    send_count = np.bincount(dest_rank, minlength=comm_size).astype(np.int64)
    send_offset = np.cumsum(send_count) - send_count
    recv_count = np.empty(comm_size, dtype=np.int64)
    comm.Alltoall(send_count, recv_count)
    recv_offset = np.cumsum(recv_count) - recv_count
    nr_recv = np.sum(recv_count)

    received = {}
    for name in list(particles):
        sendbuf = particles.pop(name)[order]
        recvbuf = np.empty((nr_recv,) + sendbuf.shape[1:], dtype=sendbuf.dtype)
        # Number of values per particle (e.g. 3 for positions)
        nvalues = int(np.prod(sendbuf.shape[1:]))
        psort.my_alltoallv(
            sendbuf.reshape(-1),
            nvalues * send_count,
            nvalues * send_offset,
            recvbuf.reshape(-1),
            nvalues * recv_count,
            nvalues * recv_offset,
            comm=comm,
        )
        del sendbuf
        received[name] = recvbuf
    return received


def compute_patch_properties(particles, boxsize):
    """
    Compute the properties of each patch from the particles it contains.
    particles is a dict with the group index ("grnr"), position ("pos") and
    mass ("mass") of the particles on this rank. The arrays are removed from
    the dict, to limit memory use.

    All the particles of each patch are sent to a single rank, so the
    properties can then be computed without further communication.

    Returns arrays (distributed over ranks) of the group index, number of
    particles, total mass, centre of mass, and the distance from the centre
    to the furthest particle.
    """
    boxsize = np.broadcast_to(np.asarray(boxsize, dtype=np.float64), (3,))

    # Find the unique group indexes and the number of particles in each. The
    # result is sorted by group index and distributed over the ranks.
    group_ids, sizes = psort.parallel_unique(
        particles["grnr"], comm=comm, return_counts=True, repartition_output=True
    )

    # Assign each group to a rank, such that each rank has a contiguous range
    # of group indexes and roughly the same number of particles. A single
    # group with more particles than this average will still go to one rank.
    nr_parts_local = np.sum(sizes)
    nr_parts_total = comm.allreduce(nr_parts_local)
    parts_before = comm.scan(nr_parts_local) - nr_parts_local
    first_part = parts_before + np.cumsum(sizes) - sizes
    parts_per_rank = max(nr_parts_total / comm_size, 1.0)
    group_rank = np.minimum(
        (first_part // parts_per_rank).astype(np.int64), comm_size - 1
    )
    del sizes, first_part

    # Find the lowest group index assigned to each rank, or to any later rank
    # if a rank is assigned no groups
    max_id = np.iinfo(np.int64).max
    first_on_rank = np.searchsorted(group_rank, np.arange(comm_size), side="left")
    local_first_group = np.full(comm_size, max_id, dtype=np.int64)
    has_group = first_on_rank < group_ids.shape[0]
    local_first_group[has_group] = group_ids[first_on_rank[has_group]]
    first_group = np.empty(comm_size, dtype=np.int64)
    comm.Allreduce(local_first_group, first_group, op=MPI.MIN)
    del group_ids, group_rank, first_on_rank, local_first_group, has_group

    # Send each particle to the rank which has its group
    dest_rank = np.searchsorted(first_group, particles["grnr"], side="right") - 1
    particles = exchange_particles(particles, dest_rank)
    del dest_rank
    part_pos = particles["pos"]
    part_mass = particles["mass"]

    # Find the groups on this rank, and the index of each particle's group
    group_ids, idx, sizes = np.unique(
        particles.pop("grnr"), return_inverse=True, return_counts=True
    )
    nr_groups = group_ids.shape[0]

    # Total mass of each patch
    mass = np.bincount(idx, weights=part_mass, minlength=nr_groups)
    if comm.allreduce(np.any(mass <= 0), op=MPI.LOR):
        abort("Found a patch with zero or negative mass")

    centre = np.empty((nr_groups, 3), dtype=np.float64)
    part_radius2 = np.zeros(part_mass.shape[0], dtype=np.float64)
    for dim in range(3):
        # Patches can be split by the periodic boundary, and can be a large
        # fraction of the box size. To find a reference point near the middle
        # of each patch we treat each coordinate as an angle around the box,
        # and compute the mass weighted circular mean. This is only used as
        # the origin for the centre of mass calculation below.
        angle = 2 * np.pi * part_pos[:, dim] / boxsize[dim]
        sin_sum = np.bincount(
            idx, weights=part_mass * np.sin(angle), minlength=nr_groups
        )
        cos_sum = np.bincount(
            idx, weights=part_mass * np.cos(angle), minlength=nr_groups
        )
        del angle
        origin = (np.arctan2(sin_sum, cos_sum) % (2 * np.pi)) * (
            boxsize[dim] / (2 * np.pi)
        )
        del sin_sum, cos_sum

        # Positions relative to the reference point. These are correct if all
        # the particles are within boxsize/2 of it, which is checked below.
        dx = periodic_wrap(part_pos[:, dim] - origin[idx], boxsize[dim])

        # Centre of mass of each patch
        centre_sum = np.bincount(idx, weights=part_mass * dx, minlength=nr_groups)
        centre[:, dim] = (centre_sum / mass + origin) % boxsize[dim]
        del dx, origin, centre_sum

        # Contribution to the distance of each particle from the centre
        dx = periodic_wrap(part_pos[:, dim] - centre[idx, dim], boxsize[dim])
        part_radius2 += dx**2
        del dx

    # Distance from the centre of mass to the furthest particle
    radius = np.zeros(nr_groups, dtype=np.float64)
    np.maximum.at(radius, idx, np.sqrt(part_radius2))
    del part_radius2, idx, part_pos, part_mass, particles

    # SOAP wraps particle positions to within boxsize/2 of the halo centre,
    # so it can't process patches which extend further than this
    max_radius = comm.allreduce(np.max(radius) if nr_groups > 0 else 0, op=MPI.MAX)
    if max_radius >= 0.5 * np.min(boxsize):
        abort(
            f"A patch has radius {max_radius}, which is too large compared "
            f"with the box size {boxsize}"
        )

    return group_ids, sizes, mass, centre, radius


def write_membership_header(target_snapshot, output_membership, nr_files, args):
    """
    Write the header of each output membership file. This is the same as the
    header written by SOAP/group_membership.py
    """
    files_on_rank = phdf5.assign_files(nr_files, comm_size)
    first_file = np.cumsum(files_on_rank) - files_on_rank
    for file_nr in range(
        first_file[comm_rank], first_file[comm_rank] + files_on_rank[comm_rank]
    ):
        with h5py.File(target_snapshot.format(file_nr=file_nr), "r") as infile:
            header = {
                attr: infile["Header"].attrs[attr]
                for attr in SNAPSHOT_HEADER_ATTRS
                if attr in infile["Header"].attrs
            }
        header.update(
            {
                "Code": "SOAP",
                "OutputType": "Membership",
                "SnapshotDate": time.strftime("%H:%M:%S %Y-%m-%d GMT", time.gmtime()),
                "halo_format": "IC patches",
                "reference_snapshot": args.reference_snapshot,
                "reference_membership": args.reference_membership,
                "swift_filename": target_snapshot,
                "ptypes": args.ptypes,
            }
        )
        with h5py.File(output_membership.format(file_nr=file_nr), "r+") as outfile:
            group = outfile.create_group("Header")
            for k, v in header.items():
                group.attrs[k] = v


def write_catalogue(filename, target_snapshot, ptypes, data, args):
    """
    Write the patch catalogue in the SWIFT FOF format. Only called on rank 0.
    """
    nr_groups = data["GroupIDs"].shape[0]
    dimensionless_attrs = membership_dataset_attrs()["GroupNr_bound"]
    del dimensionless_attrs["Description"]

    with h5py.File(target_snapshot.format(file_nr=0), "r") as infile:
        # Use the units of the particle positions and masses
        length_attrs = dict(infile[f"{ptypes[0]}/Coordinates"].attrs)
        mass_attrs = dict(infile[f"{ptypes[0]}/{mass_dataset(ptypes[0])}"].attrs)

        with h5py.File(filename, "w") as outfile:
            for group in COPY_GROUPS:
                if group in infile:
                    infile.copy(group, outfile)

            header = outfile.create_group("Header")
            for attr in ("BoxSize", "Dimension", "Redshift", "Scale-factor", "Time"):
                if attr in infile["Header"].attrs:
                    header.attrs[attr] = infile["Header"].attrs[attr]
            header.attrs["NumFilesPerSnapshot"] = np.array([1], dtype=np.int32)
            header.attrs["ThisFile"] = np.array([0], dtype=np.int32)
            header.attrs["NumGroups_ThisFile"] = np.array([nr_groups], dtype=np.int64)
            header.attrs["NumGroups_Total"] = np.array([nr_groups], dtype=np.int64)

            # Record how the catalogue was made
            info = outfile.create_group("PatchCatalogue")
            info.attrs["reference_snapshot"] = args.reference_snapshot
            info.attrs["reference_membership"] = args.reference_membership
            info.attrs["target_snapshot"] = target_snapshot
            info.attrs["ptypes"] = ptypes

            descriptions = {
                "GroupIDs": "Index of the halo in the reference halo catalogue",
                "Sizes": "Number of particles in the patch",
                "Masses": "Total mass of the particles in the patch",
                "Centres": "Centre of mass of the patch",
                "Radii": "Distance to the particle furthest from the centre",
            }
            units = {
                "GroupIDs": dimensionless_attrs,
                "Sizes": dimensionless_attrs,
                "Masses": mass_attrs,
                "Centres": length_attrs,
                "Radii": length_attrs,
            }
            groups = outfile.create_group("Groups")
            for name in descriptions:
                dset = groups.create_dataset(name, data=data[name])
                for k, v in units[name].items():
                    dset.attrs[k] = v
                dset.attrs["Description"] = descriptions[name]


def create_ic_patch_catalogue(args):

    if comm_rank == 0:
        start_time = time.time()
        print(f"Running with {comm_size} ranks")
        for k, v in vars(args).items():
            print(f"  {k}: {v}")

    # Check output filenames are consistent with the target snapshot
    if ("{file_nr}" in args.target_snapshot) != ("{file_nr}" in args.output_membership):
        abort(
            "The output membership filename must contain {file_nr} if "
            "(and only if) the target snapshot filename does"
        )

    # Determine particle types in each set of files
    if comm_rank == 0:
        target_header, target_ptypes = read_header(args.target_snapshot)
        _, ref_ptypes = read_header(args.reference_snapshot)
        _, memb_ptypes = read_header(args.reference_membership)
    else:
        target_header, target_ptypes, ref_ptypes, memb_ptypes = None, None, None, None
    target_header, target_ptypes, ref_ptypes, memb_ptypes = comm.bcast(
        (target_header, target_ptypes, ref_ptypes, memb_ptypes)
    )
    for ptype in args.ptypes:
        if not (
            ptype in target_ptypes and ptype in ref_ptypes and ptype in memb_ptypes
        ):
            abort(f"{ptype} is missing from one of the input files")
    boxsize = target_header["BoxSize"]

    # Open the input files
    file_nr_attr = ("Header", "NumFilesPerSnapshot")
    ref_snap = phdf5.MultiFile(args.reference_snapshot, file_nr_attr=file_nr_attr)
    ref_memb = phdf5.MultiFile(args.reference_membership, file_nr_attr=file_nr_attr)
    target_snap = phdf5.MultiFile(args.target_snapshot, file_nr_attr=file_nr_attr)
    if ref_snap.all_file_indexes.shape != ref_memb.all_file_indexes.shape:
        abort("Reference snapshot and membership have different numbers of files")

    # Ensure the output directories exist
    if comm_rank == 0:
        for filename in (args.output_membership, args.output_catalogue):
            dirname = os.path.dirname(os.path.abspath(filename))
            os.makedirs(dirname, exist_ok=True)
    comm.barrier()

    # Loop over all particle types in the target snapshot, writing out the
    # membership files and storing the particles in patches
    attrs = {"GroupNr_bound": membership_dataset_attrs()["GroupNr_bound"]}
    part_grnr, part_pos, part_mass = [], [], []
    mode = "w"
    for ptype in target_ptypes:
        message(f"Processing {ptype}")
        # Number of particles in each file which are read/written by this rank
        elements_per_file = target_snap.get_elements_per_file(
            "ParticleIDs", group=ptype
        )
        if ptype in args.ptypes:
            target_grnr, pos, mass, grnr = match_particles(
                ptype, ref_snap, ref_memb, target_snap
            )
            part_grnr.append(grnr)
            part_pos.append(pos)
            part_mass.append(mass)
        else:
            # Particle type not used, so it's not in any patch. We don't need
            # to read the particles, only to know how many this rank writes.
            nr_parts = sum(elements_per_file.values())
            target_grnr = -np.ones(nr_parts, dtype=np.int64)

        message(f"  Writing membership")
        target_snap.write(
            {"GroupNr_bound": target_grnr},
            elements_per_file,
            filenames=args.output_membership,
            mode=mode,
            group=ptype,
            attrs=attrs,
        )
        mode = "r+"
        del target_grnr
    comm.barrier()
    write_membership_header(
        args.target_snapshot,
        args.output_membership,
        target_header["NumFilesPerSnapshot"][0],
        args,
    )
    comm.barrier()

    # Compute the properties of the patches
    message("Computing patch properties")
    # Pass the particles in a dict, so the arrays can be freed as they are used
    particles = {
        "grnr": np.concatenate(part_grnr),
        "pos": np.concatenate(part_pos).astype(np.float64),
        "mass": np.concatenate(part_mass).astype(np.float64),
    }
    del part_grnr, part_pos, part_mass
    group_ids, sizes, mass, centre, radius = compute_patch_properties(
        particles, boxsize
    )
    del particles

    # Gather the catalogue on rank 0 and write it out
    data = {
        "GroupIDs": gather_array(group_ids, comm=comm),
        "Sizes": gather_array(sizes.astype(np.int64), comm=comm),
        "Masses": gather_array(mass, comm=comm),
        "Centres": gather_array(centre, comm=comm),
        "Radii": gather_array(radius, comm=comm),
    }
    if comm_rank == 0:
        order = np.argsort(data["GroupIDs"])
        data = {name: arr[order] for name, arr in data.items()}
        nr_groups = data["GroupIDs"].shape[0]
        print(f"Writing catalogue with {nr_groups} patches")
        write_catalogue(
            args.output_catalogue, args.target_snapshot, args.ptypes, data, args
        )
        print(f"Took {int(time.time() - start_time)} seconds")
    comm.barrier()
    message("Done.")


if __name__ == "__main__":

    from virgo.mpi.util import MPIArgumentParser

    parser = MPIArgumentParser(
        comm=comm,
        description=(
            "Find the particles bound to halos in a reference snapshot in "
            "a target snapshot, and write membership files and a FOF-like "
            "catalogue of the resulting patches."
        ),
    )
    parser.add_argument(
        "--reference-snapshot",
        type=str,
        required=True,
        help="Format string for the reference snapshot files, e.g. at z=0",
    )
    parser.add_argument(
        "--reference-membership",
        type=str,
        required=True,
        help="Format string for the membership files of the reference snapshot",
    )
    parser.add_argument(
        "--target-snapshot",
        type=str,
        required=True,
        help="Format string for the target snapshot files, e.g. the ICs",
    )
    parser.add_argument(
        "--output-membership",
        type=str,
        required=True,
        help="Format string for the output membership files",
    )
    parser.add_argument(
        "--output-catalogue",
        type=str,
        required=True,
        help="Name of the output catalogue file",
    )
    parser.add_argument(
        "--ptypes",
        type=str,
        nargs="+",
        default=["PartType1"],
        help="Particle types to use (default: PartType1)",
    )
    args = parser.parse_args()

    create_ic_patch_catalogue(args)
