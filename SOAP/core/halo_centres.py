#!/bin/env python

import os.path
import threading

from mpi4py import MPI
import h5py
import numpy as np
import unyt

import virgo.util.match
import virgo.mpi.parallel_sort as psort

from SOAP.catalogue_readers import (
    read_vr,
    read_hbtplus,
    read_subfind,
    read_subfind_eagle,
    read_rockstar,
    read_swift_fof,
)
from . import domain_decomposition
from .combine_chunks import sub_snapnum
from .mpi_tags import HALO_REQUEST_TAG, HALO_RESPONSE_TAG
from .sleepy_recv import sleepy_recv


class SOCatalogue:
    def __init__(
        self,
        comm,
        a_unit,
        registry,
        boxsize,
        halo_prop_list,
        args,
    ):
        """
        This reads in the halo catalogue and stores the halo properties in a
        dict of unyt_arrays, self.local_halo, distributed over all ranks of
        communicator comm.

        self.local_halo["read_radius"] contains the radius to read in about
        the potential minimum of each halo.

        self.local_halo["search_radius"] contains an initial guess for the
        radius we need to search to reach the required overdensity. This will
        be increased up to read_radius if necessary.

        Both read_radius and search_radius will be set to be at least as large
        as the largest physical_radius_mpc specified by the halo property
        calculations.
        """

        comm_rank = comm.Get_rank()
        comm_size = comm.Get_size()

        # Get SWIFT's definition of physical and comoving Mpc units
        swift_pmpc = unyt.Unit("swift_mpc", registry=registry)
        swift_cmpc = unyt.Unit(a_unit * swift_pmpc, registry=registry)
        swift_msun = unyt.Unit("swift_msun", registry=registry)

        # Get expansion factor as a float
        a = a_unit.base_value

        # Read the input halo catalogue
        common_props = (
            "index",
            "cofp",
            "search_radius",
            "is_central",
            "nr_bound_part",
            "nr_unbound_part",
        )
        halo_basename = sub_snapnum(args.halo_basename, args.snapshot_nr)
        if args.halo_format == "VR":
            halo_data = read_vr.read_vr_catalogue(
                comm, halo_basename, a_unit, registry, boxsize
            )
        elif args.halo_format == "HBTplus":
            halo_data = read_hbtplus.read_hbtplus_catalogue(
                comm,
                halo_basename,
                a_unit,
                registry,
                boxsize,
                index_by_track_id=args.index_by_track_id,
            )
        elif args.halo_format == "Subfind":
            halo_data = read_subfind.read_gadget4_catalogue(
                comm, halo_basename, a_unit, registry, boxsize
            )
        elif args.halo_format == "SubfindEagle":
            halo_data = read_subfind_eagle.read_subfind_catalogue(
                comm, halo_basename, a_unit, registry, boxsize
            )
        elif args.halo_format == "Rockstar":
            halo_data = read_rockstar.read_rockstar_catalogue(
                comm, halo_basename, a_unit, registry, boxsize
            )
        elif args.halo_format == "FOF":
            halo_data = read_swift_fof.read_swift_fof_catalogue(
                comm, halo_basename, a_unit, registry, boxsize
            )
        else:
            raise RuntimeError(f"Halo format {args.halo_format} not recognised!")

        # Add halo finder prefix to halo finder specific quantities:
        # This in case different finders use the same property names.
        local_halo = {}
        for name in halo_data:
            if name in common_props:
                local_halo[name] = halo_data[name]
            else:
                local_halo[f"{args.halo_format}/{name}"] = halo_data[name]
        del halo_data

        # Only keep halos in the supplied list of halo IDs.
        if args.halo_indices is not None:
            halo_indices = np.asarray(args.halo_indices, dtype=np.int64)
            nr_requested = halo_indices.shape[0]
            have_match = np.zeros(nr_requested, dtype=np.int8)
            if local_halo["index"].shape[0]:
                keep = np.zeros_like(local_halo["index"], dtype=bool)
                matching_index = virgo.util.match.match(
                    halo_indices, local_halo["index"]
                )
                have_match[:] = matching_index >= 0
                keep[matching_index[have_match.astype(bool)]] = True
                for name in local_halo:
                    local_halo[name] = local_halo[name][keep, ...]

            # Report any requested halos which are not in the catalogue. This
            # is collective, so it must be done on all ranks.
            comm.Allreduce(MPI.IN_PLACE, have_match, op=MPI.MAX)
            have_match = have_match.astype(bool)
            nr_matched = np.sum(have_match)
            if comm_rank == 0:
                print(f"Matched {nr_matched} of {nr_requested} requested halo indices")
                if nr_matched < nr_requested:
                    # Written to the directory SOAP is being run from, and
                    # named after the output catalogue
                    output_file = sub_snapnum(args.output_file, args.snapshot_nr)
                    basename = os.path.basename(output_file)
                    basename = os.path.splitext(basename)[0]
                    filename = f"{basename}_unmatched_halo_indices.txt"
                    np.savetxt(filename, halo_indices[~have_match], fmt="%d")
                    print(f"WARNING: wrote unmatched halo indices to {filename}")

        # Discard satellites, if necessary
        if args.centrals_only:
            keep = local_halo["is_central"] == 1
            for name in local_halo:
                local_halo[name] = local_halo[name][keep, ...]

        # For testing: limit number of halos processed
        if args.max_halos > 0:
            nr_halos_local = len(local_halo["index"])
            nr_halos_prev = comm.scan(nr_halos_local) - nr_halos_local
            nr_keep_local = args.max_halos - nr_halos_prev
            if nr_keep_local < 0:
                nr_keep_local = 0
            if nr_keep_local > nr_halos_local:
                nr_keep_local = nr_halos_local
            for name in local_halo:
                local_halo[name] = local_halo[name][:nr_keep_local, ...]

        # Repartition halos
        nr_halos = local_halo["index"].shape[0]
        total_nr_halos = comm.allreduce(nr_halos)
        ndesired = np.zeros(comm_size, dtype=int)
        ndesired[:] = total_nr_halos // comm_size
        ndesired[: total_nr_halos % comm_size] += 1
        for name in local_halo:
            local_halo[name] = psort.repartition(local_halo[name], ndesired, comm=comm)

        if total_nr_halos == 0:
            # There are no halos (e.g. at high redshift), so there are no
            # chunks to process. An empty catalogue will be written.
            if comm_rank == 0:
                print("No halos found, an empty catalogue will be written", flush=True)
            chunk_size = np.zeros(0, dtype=int)
        else:
            # Assign halos to chunk tasks:
            # This sorts the halos by chunk across all MPI ranks and returns the size of each chunk.
            chunk_size = domain_decomposition.peano_decomposition(
                boxsize,
                local_halo,
                args.chunks,
                comm,
                args.separate_chunks,
            )
        self.nr_chunks = chunk_size.shape[0]

        # Store total number of halos
        self.nr_local_halos = local_halo["index"].shape[0]
        self.nr_halos = comm.allreduce(self.nr_local_halos, op=MPI.SUM)

        # Compute initial radius to read in about each halo
        local_halo["read_radius"] = local_halo["search_radius"].copy()
        min_radius = args.min_read_radius_cmpc * swift_cmpc
        local_halo["read_radius"] = local_halo["read_radius"].clip(min=min_radius)

        # Find minimum physical radius to read in
        physical_radius_mpc = 0.0
        for halo_prop in halo_prop_list:
            # Skip halo_types with a filter
            if halo_prop.halo_filter != "basic":
                continue
            physical_radius_mpc = max(
                physical_radius_mpc, halo_prop.physical_radius_mpc
            )
            physical_radius_mpc = unyt.unyt_quantity(
                physical_radius_mpc, units=swift_pmpc
            )

        if args.record_halo_timings:
            # Total amount of time spent processing this halo
            local_halo["process_time"] = unyt.unyt_array(
                np.zeros(local_halo["index"].shape[0], dtype=np.float32),
                units=unyt.dimensionless,
                registry=registry,
            )
            # Number of loops before target density was reached
            local_halo["n_loop"] = unyt.unyt_array(
                np.zeros(local_halo["index"].shape[0], dtype=np.float32),
                units=unyt.dimensionless,
                registry=registry,
            )
            # Number of times this halo was processed (a halo will have to be
            # reprocessed if it's target density is not reached with the region
            # currently loaded in memory)
            local_halo["n_process"] = unyt.unyt_array(
                np.zeros(local_halo["index"].shape[0], dtype=np.float32),
                units=unyt.dimensionless,
                registry=registry,
            )
            for halo_prop in halo_prop_list:
                # Total time taken for this halo prop
                local_halo[f"{halo_prop.name}_total_time"] = unyt.unyt_array(
                    np.zeros(local_halo["index"].shape[0], dtype=np.float32),
                    units=unyt.dimensionless,
                    registry=registry,
                )
                # Time taken the final time we calculated this halo_prop. This is needed
                # certain halo_prop can throw exceptions which require them to be reprocessed,
                # and so we want to know how often that happens
                local_halo[f"{halo_prop.name}_final_time"] = unyt.unyt_array(
                    np.zeros(local_halo["index"].shape[0], dtype=np.float32),
                    units=unyt.dimensionless,
                    registry=registry,
                )

        # Ensure that both the initial search radius and the radius to read in
        # are >= the minimum physical radius required by property calculations
        local_halo["read_radius"] = local_halo["read_radius"].clip(
            min=physical_radius_mpc
        )
        local_halo["search_radius"] = local_halo["search_radius"].clip(
            min=physical_radius_mpc
        )

        # Determine what range of halos is stored on each MPI rank
        self.local_halo = local_halo
        self.local_halo_offset = comm.scan(self.nr_local_halos) - self.nr_local_halos

        # Determine global offset to the first halo in each chunk
        self.chunk_size = chunk_size
        self.chunk_offset = np.cumsum(chunk_size) - chunk_size

        # Determine local offset to the first halo in each chunk.
        # This will be different on each MPI rank.
        self.local_chunk_size = np.zeros(self.nr_chunks, dtype=int)
        self.local_chunk_offset = np.zeros(self.nr_chunks, dtype=int)
        for chunk_nr in range(self.nr_chunks):
            # Find the range of local halos which are in this chunk (may be none)
            i1 = self.chunk_offset[chunk_nr] - self.local_halo_offset
            if i1 < 0:
                i1 = 0
            i2 = (
                self.chunk_offset[chunk_nr]
                + self.chunk_size[chunk_nr]
                - self.local_halo_offset
            )
            if i2 > self.nr_local_halos:
                i2 = self.nr_local_halos
            # Record the range
            if i2 > i1:
                self.local_chunk_size[chunk_nr] = i2 - i1
                self.local_chunk_offset[chunk_nr] = i1
            else:
                self.local_chunk_size[chunk_nr] = 0
                self.local_chunk_offset[chunk_nr] = 0
        assert np.all(comm.allreduce(self.local_chunk_size) == chunk_size)

        # Now, for each chunk we need to know which MPI ranks have halos from that chunk.
        # Here we make an array with one element per chunk. Each MPI rank enters its own rank
        # index in every chunk for which it has >0 halos. We then find the min and max of
        # each array element over all MPI ranks.
        chunk_min_rank = (
            np.ones(self.nr_chunks, dtype=int) * comm_size
        )  # One more than maximum rank
        chunk_max_rank = (
            np.ones(self.nr_chunks, dtype=int) - 1
        )  # One less than minimum rank
        for chunk_nr in range(self.nr_chunks):
            if self.local_chunk_size[chunk_nr] > 0:
                chunk_min_rank[chunk_nr] = comm_rank
                chunk_max_rank[chunk_nr] = comm_rank
        comm.Allreduce(MPI.IN_PLACE, chunk_min_rank, op=MPI.MIN)
        comm.Allreduce(MPI.IN_PLACE, chunk_max_rank, op=MPI.MAX)
        assert np.all(chunk_min_rank < comm_size)
        assert np.all(chunk_min_rank >= 0)
        assert np.all(chunk_max_rank < comm_size)
        assert np.all(chunk_max_rank >= 0)

        # Check that chunk_[min|max]_rank is consistent with local_chunk_size
        for chunk_nr in range(self.nr_chunks):
            assert (
                comm_rank >= chunk_min_rank[chunk_nr]
                and comm_rank <= chunk_max_rank[chunk_nr]
            ) == (self.local_chunk_size[chunk_nr] > 0)

        self.chunk_min_rank = chunk_min_rank
        self.chunk_max_rank = chunk_max_rank

        # Store halo property names in an order which is consistent between MPI ranks
        self.prop_names = sorted(self.local_halo.keys())
        self.comm = comm

        # Store the number of halos in each chunk on every MPI rank:
        # rank_chunk_sizes[rank_nr][chunk_nr] stores the number of elements in
        # chunk chunk_nr on rank rank_nr.
        self.rank_chunk_sizes = comm.allgather(self.local_chunk_size)

    def process_requests(self):
        """
        Wait for and respond to requests for halo data.
        To be run in a separate thread. Request chunk -1 to terminate.
        """
        comm = self.comm

        while True:

            # Receive the requested chunk number and check where the request came form
            status = MPI.Status()
            chunk_nr = int(sleepy_recv(self.comm, HALO_REQUEST_TAG, status=status))
            src_rank = status.Get_source()
            if chunk_nr < 0:
                break
            assert (
                self.local_chunk_size[chunk_nr] > 0
            )  # Should only get requests for chunks we have locally

            # Return our local part of the halo catalogue arrays for the
            # requested chunk.
            for name in self.prop_names:
                i1 = self.local_chunk_offset[chunk_nr]
                i2 = self.local_chunk_offset[chunk_nr] + self.local_chunk_size[chunk_nr]
                sendbuf = self.local_halo[name][i1:i2, ...]
                comm.Send(sendbuf, dest=src_rank, tag=HALO_RESPONSE_TAG)

    def start_request_thread(self):
        """
        Start a thread to respond to requests for halos
        """
        self.request_thread = threading.Thread(target=self.process_requests)
        self.request_thread.start()

    def request_chunk(self, chunk_nr):
        """
        Request the halo catalogue for the specified chunk from whichever
        MPI ranks contain the halos.
        """
        comm = self.comm

        # Determine which ranks in comm_world contain parts of chunk chunk_nr
        rank_nrs = list(
            range(self.chunk_min_rank[chunk_nr], self.chunk_max_rank[chunk_nr] + 1)
        )
        nr_ranks = len(rank_nrs)

        # Determine how many halos we will receive in total
        nr_halos = sum(
            [self.rank_chunk_sizes[rank_nr][chunk_nr] for rank_nr in rank_nrs]
        )
        assert nr_halos == self.chunk_size[chunk_nr]

        # Allocate the output arrays. These are the same as our local part of
        # the halo catalogue except that the size in the first dimension is
        # the size of the chunk to receive.
        data = {}
        for name in self.prop_names:
            dtype = self.local_halo[name].dtype
            units = self.local_halo[name].units
            shape = (nr_halos,) + self.local_halo[name].shape[1:]
            data[name] = unyt.unyt_array(np.ndarray(shape, dtype=dtype), units=units)

        # Submit requests for halo data
        send_requests = []
        for rank_nr in rank_nrs:
            send_requests.append(
                comm.isend(chunk_nr, dest=rank_nr, tag=HALO_REQUEST_TAG)
            )

        # Post receives for the halo arrays
        recv_requests = []
        offset = 0
        for rank_nr in rank_nrs:
            count = self.rank_chunk_sizes[rank_nr][chunk_nr]
            for name in self.prop_names:
                recv_requests.append(
                    comm.Irecv(
                        data[name][offset : offset + count, ...],
                        source=rank_nr,
                        tag=HALO_RESPONSE_TAG,
                    )
                )
            offset += count

        # Wait for all communications to complete
        MPI.Request.waitall(send_requests + recv_requests)

        return data

    def stop_request_thread(self):
        """
        Send a terminate signal to the request thread then join it.
        Need to be sure that no requests are pending before calling this,
        which should be the guaranteed if all chunk tasks have completed.
        """

        # This send should match a pending sleepy_recv() on this rank's halo request thread
        self.comm.send(-1, dest=self.comm.Get_rank(), tag=HALO_REQUEST_TAG)

        # Request thread should now be returning
        self.request_thread.join()
