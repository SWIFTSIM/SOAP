#!/bin/env python

import numpy as np
from mpi4py import MPI
import virgo.mpi.parallel_sort as ps

from SOAP.core import shared_array


class SharedMesh:
    def __init__(self, comm, pos, resolution):
        """
        Build a mesh in shared memory which can be used to find
        particles in a particular region. Input is assumed to
        already be wrapped so we don't need to consider the periodic
        boundary.

        Input positions are stored in a SharedArray instance. Setting
        up the mesh is a collective operation over communicator comm.
        """

        comm_rank = comm.Get_rank()

        # Catch the case where there are zero particles on any rank
        if pos.full.shape[0] == 0:
            self.empty = True
            return
        else:
            self.empty = False

        # First, we need to establish a bounding box for the particles.
        # Some ranks might have no particles.
        if pos.local.shape[0] > 0:
            # This rank has particles, so find min and max coords
            pos_min_local = np.amin(pos.local, axis=0)
            pos_max_local = np.amax(pos.local, axis=0)
        else:
            # This rank has no particles so set local min and max coordinates
            # to maximum and minimum possible float values respectively.
            finfo = np.finfo(pos.local.dtype)
            pos_min_local = np.empty_like(pos.local, shape=(3,))
            pos_min_local[:] = finfo.max
            pos_max_local = np.empty_like(pos.local, shape=(3,))
            pos_max_local[:] = finfo.min

        # Then we can evaluate the minimum and maximum coordinates across
        # ranks which have particles with an allreduce.
        # Multiplication by 1 is needed because of https://github.com/SWIFTSIM/SOAP/pull/58
        self.pos_min = np.empty_like(pos_min_local * 1)
        comm.Allreduce(pos_min_local * 1, self.pos_min, op=MPI.MIN)
        self.pos_max = np.empty_like(pos_max_local * 1)
        comm.Allreduce(pos_max_local * 1, self.pos_max, op=MPI.MAX)

        # If all particles are at the same coordinates (e.g. if only one
        # particle exists), impose an arbitrary non-zero cell size.
        for i in range(3):
            if self.pos_min[i] == self.pos_max[i]:
                self.pos_max[i] = self.pos_min[i] + 1.0 * self.pos_min[i].units
        assert np.all(pos.local >= self.pos_min)
        assert np.all(pos.local <= self.pos_max)
        assert np.all(self.pos_max > self.pos_min)

        # Determine the cell size
        self.resolution = int(resolution)
        nr_cells = self.resolution**3
        self.cell_size = (self.pos_max - self.pos_min) / self.resolution

        # Determine which cell each particle in the local part of pos belongs to
        cell_idx = np.floor(
            (pos.local - self.pos_min[None, :]) / self.cell_size[None, :]
        ).value.astype(np.int32)
        cell_idx = np.clip(cell_idx, 0, self.resolution - 1)
        cell_idx = (
            cell_idx[:, 0]
            + self.resolution * cell_idx[:, 1]
            + (self.resolution**2) * cell_idx[:, 2]
        )

        # Count local particles per cell
        local_count = np.bincount(cell_idx, minlength=nr_cells)
        # Allocate a shared array to store the global count
        shape = (nr_cells,) if comm_rank == 0 else (0,)
        self.cell_count = shared_array.SharedArray(shape, local_count.dtype, comm)
        # Accumulate local counts to the shared array
        if comm_rank == 0:
            global_count = np.empty_like(local_count)
        else:
            global_count = None
        comm.Reduce(local_count, global_count, op=MPI.SUM, root=0)
        if comm_rank == 0:
            self.cell_count.full[:] = global_count
        comm.barrier()
        self.cell_count.sync()

        # Compute offset to each cell
        self.cell_offset = shared_array.SharedArray(shape, local_count.dtype, comm)
        if comm_rank == 0:
            self.cell_offset.full[0] = 0
            if len(self.cell_offset.full) > 1:
                self.cell_offset.full[1:] = np.cumsum(self.cell_count.full[:-1])
        comm.barrier()
        self.cell_offset.sync()

        # Compute sorting index to put particles in order of cell
        sort_idx_local = ps.parallel_sort(cell_idx, comm=comm, return_index=True)
        del cell_idx

        # Merge local sorting indexes into a single shared array
        self.sort_idx = shared_array.SharedArray(
            sort_idx_local.shape, sort_idx_local.dtype, comm
        )
        self.sort_idx.local[:] = sort_idx_local
        comm.barrier()
        self.sort_idx.sync()

    def free(self):
        if not (self.empty):
            self.cell_count.free()
            self.cell_offset.free()
            self.sort_idx.free()

    def _cell_coords_periodic(self, centre, radius, boxsize):
        """
        Return, for each dimension, the set of mesh cell coordinates which
        overlap any periodic copy of the sphere defined by centre and radius.
        """
        # Find the coordinates in the grid to search in each dimension. Here we deal with the
        # periodic box by also considering periodic copies of the search centre and radius.
        cell_coords = [set() for _ in range(3)]
        for dim in (0, 1, 2):

            # Find leftmost periodic copy of the search radius which overlaps the mesh
            min_copy_nr = 0
            while (
                centre[dim] + (min_copy_nr - 1) * boxsize + radius >= self.pos_min[dim]
            ):
                min_copy_nr -= 1

            # Find rightmost periodic copy of the search radius which overlaps the mesh
            max_copy_nr = 0
            while (
                centre[dim] + (max_copy_nr + 1) * boxsize - radius <= self.pos_max[dim]
            ):
                max_copy_nr += 1

            # Store the grid coordinates to search in this dimension
            for copy_nr in range(min_copy_nr, max_copy_nr + 1, 1):
                min_coord = max(
                    self.pos_min[dim], centre[dim] + copy_nr * boxsize - radius
                )
                min_idx = np.floor(
                    (min_coord - self.pos_min[dim]) / self.cell_size[dim]
                ).astype(int)
                max_coord = min(
                    self.pos_max[dim], centre[dim] + copy_nr * boxsize + radius
                )
                max_idx = np.floor(
                    (max_coord - self.pos_min[dim]) / self.cell_size[dim]
                ).astype(int)
                for cell_nr in range(min_idx, max_idx + 1):
                    if cell_nr >= 0 and cell_nr < self.resolution:
                        cell_coords[dim].add(cell_nr)
        return cell_coords

    def query_radius_periodic(self, centre, radius, pos, boxsize):
        """
        Return indexes of particles which are in a sphere defined by
        centre and radius. pos should be the coordinates used to build
        the mesh. This can be called independently on different MPI ranks
        since it only reads the shared data.

        This version takes the periodic boundary into account in the sense
        that it will return a particle's index if any periodic copy of that
        particle is in the specified region.
        """

        # If there are no particles on any rank, we have nothing to do
        if self.empty:
            return np.ndarray(0, dtype=int)

        def periodic_distance_squared(pos, centre):
            dr = pos - centre[None, :]
            dr[dr > 0.5 * boxsize] -= boxsize
            dr[dr < -0.5 * boxsize] += boxsize
            return np.sum(dr**2, axis=1)

        cell_coords = self._cell_coords_periodic(centre, radius, boxsize)

        # Get the indexes of particles in the required cells
        idx = []
        for k in cell_coords[2]:
            for j in cell_coords[1]:
                for i in cell_coords[0]:
                    cell_nr = i + self.resolution * j + (self.resolution**2) * k
                    start = self.cell_offset.full[cell_nr]
                    count = self.cell_count.full[cell_nr]
                    if count > 0:
                        idx_in_cell = self.sort_idx.full[start : start + count]
                        r2 = periodic_distance_squared(pos.full[idx_in_cell, :], centre)
                        keep = r2 <= radius * radius
                        if np.sum(keep) > 0:
                            idx.append(idx_in_cell[keep])

        # Return a single array of indexes
        if len(idx) > 0:
            return np.concatenate(idx)
        else:
            return np.ndarray(0, dtype=int)

    def enclosed_profile_periodic(self, centre, radii, pos, boxsize, mass=None):
        """
        Return the number of particles, and their total mass if mass is given,
        within each of the (increasing) radii of centre, using the same
        periodic distance as query_radius_periodic. Unlike that method this
        never holds more than one mesh cell's worth of temporary arrays, so
        its memory use does not grow with the size of the sphere.

        Returns (counts, masses): counts is an int64 array and masses a unyt
        array in the units of mass (None if mass is None), both of len(radii).
        """
        nr_radii = len(radii)
        counts = np.zeros(nr_radii, dtype=np.int64)
        masses = np.zeros(nr_radii, dtype=float)
        if self.empty or nr_radii == 0:
            return counts, (None if mass is None else masses * mass.full.units)

        # Work in plain arrays in the units of the particle coordinates
        units = pos.full.units
        centre_v = centre.to(units).value.astype(float)
        radii_v = radii.to(units).value.astype(float)
        box_v = float(boxsize.to(units).value)
        assert np.all(np.diff(radii_v) >= 0)
        r2_edges = radii_v**2
        pos_v = pos.full.view(np.ndarray)
        mass_v = None if mass is None else mass.full.view(np.ndarray)

        cell_coords = self._cell_coords_periodic(centre, radii[-1], boxsize)
        for k in cell_coords[2]:
            for j in cell_coords[1]:
                for i in cell_coords[0]:
                    cell_nr = i + self.resolution * j + (self.resolution**2) * k
                    start = self.cell_offset.full[cell_nr]
                    count = self.cell_count.full[cell_nr]
                    if count == 0:
                        continue
                    idx_in_cell = self.sort_idx.full[start : start + count]
                    dr = pos_v[idx_in_cell, :] - centre_v[None, :]
                    dr[dr > 0.5 * box_v] -= box_v
                    dr[dr < -0.5 * box_v] += box_v
                    r2 = np.sum(dr**2, axis=1)
                    del dr
                    # Index of the smallest radius which contains each particle
                    bin_nr = np.searchsorted(r2_edges, r2, side="left")
                    inside = bin_nr < nr_radii
                    if not np.any(inside):
                        continue
                    bin_nr = bin_nr[inside]
                    counts += np.bincount(bin_nr, minlength=nr_radii)
                    if mass_v is not None:
                        masses += np.bincount(
                            bin_nr,
                            weights=mass_v[idx_in_cell[inside]].astype(float),
                            minlength=nr_radii,
                        )

        counts = np.cumsum(counts)
        masses = np.cumsum(masses)
        return counts, (None if mass is None else masses * mass.full.units)
