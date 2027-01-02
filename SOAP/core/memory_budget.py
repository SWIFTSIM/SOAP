#!/bin/env python

"""
Limit the memory used by halos which are being processed at the same time on
one compute node.

Each halo is processed on a single MPI rank, which copies the particles in the
halo's sphere and then works on them. In dense regions the spheres can hold
many particles, and many such halos running at once can exhaust the node's
memory. Before copying a halo's particles, a rank reserves an estimated number
of bytes from a budget shared by all ranks on the node and waits if there is
not enough left.

Rules:
  - A rank holds at most one reservation. It gives it up before asking for a
    new one (for example when its sphere grows), so waiting ranks never hold
    memory and there is no deadlock.
  - A reservation is always granted if nothing else is reserved, even if it is
    larger than the budget. Such a halo then runs alone on the node.
  - A rank which has waited for room for longer than priority_wait seconds is
    given priority: no rank without priority takes a new reservation until the
    priority ranks have theirs. This stops a large halo from waiting for ever
    while smaller halos keep taking the room it needs.
"""

import time

import numpy as np
from mpi4py import MPI

from SOAP.core import memory_use, shared_array

GB = 1024**3

# Slots in the shared counter array
_RESERVED = 0  # bytes currently reserved on the node
_PRIORITY = 1  # number of ranks waiting with priority
_PEAK = 2  # largest number of bytes reserved at once


class HaloMemoryBudget:
    def __init__(
        self, comm, fraction, bytes_per_particle, priority_wait=30.0, poll=0.2
    ):
        """
        Collective on comm, which should contain the ranks on one node.

        The budget is fraction times the memory available on the node when
        this is called, i.e. after the particle data and mesh are in memory.
        """
        self.comm = comm
        self.bytes_per_particle = float(bytes_per_particle)
        self.priority_wait = priority_wait
        self.poll = poll
        self.held = 0
        self.is_priority = False
        self.wait_time = 0.0
        self.nr_waits = 0
        self.max_request = 0

        free_gb = None
        if comm.Get_rank() == 0:
            _, free_gb = memory_use.get_memory_use()
        free_gb = comm.bcast(free_gb)
        self.free_gb_at_start = free_gb
        self.min_free_gb = float("inf") if free_gb is None else free_gb
        self.enabled = fraction > 0 and free_gb is not None
        self.budget = int(fraction * free_gb * GB) if self.enabled else 0

        self.counters = None
        if self.enabled:
            local_shape = (3,) if comm.Get_rank() == 0 else (0,)
            self.counters = shared_array.SharedArray(local_shape, np.int64, comm)
            if comm.Get_rank() == 0:
                self.counters.full[:] = 0
            self.counters.sync()
            comm.barrier()

    def _fetch_and_op(self, slot, value, op=MPI.SUM):
        """Atomically apply op(value) to a counter and return its old value"""
        result = np.zeros(1, dtype=np.int64)
        origin = np.array([value], dtype=np.int64)
        win = self.counters.win
        win.Lock(0)
        win.Fetch_and_op(origin, result, 0, target_disp=slot, op=op)
        win.Unlock(0)
        return int(result[0])

    def _read(self, slot):
        return self._fetch_and_op(slot, 0, op=MPI.NO_OP)

    def release(self):
        """Give up this rank's reservation, if any"""
        if self.enabled and self.held > 0:
            self._fetch_and_op(_RESERVED, -self.held)
            self.held = 0

    def acquire(self, nr_particles):
        """
        Reserve memory for a sphere with nr_particles particles, waiting until
        there is room. Any reservation this rank already holds is released
        first, so the caller must have dropped its previous particle arrays.
        """
        if not self.enabled:
            return
        self.release()
        want = max(1, int(nr_particles * self.bytes_per_particle))
        self.max_request = max(self.max_request, want)
        t0 = time.time()
        fit_wait = 0.0
        waited = False
        while True:
            if (not self.is_priority) and self._read(_PRIORITY) > 0:
                # A rank with priority is waiting for room: don't take any
                waited = True
                time.sleep(self.poll)
                continue
            old = self._fetch_and_op(_RESERVED, want)
            if old == 0 or old + want <= self.budget:
                self.held = want
                self._fetch_and_op(_PEAK, old + want, op=MPI.MAX)
                if self.is_priority:
                    self._fetch_and_op(_PRIORITY, -1)
                    self.is_priority = False
                break
            # Not enough room: undo and wait
            self._fetch_and_op(_RESERVED, -want)
            waited = True
            t1 = time.time()
            time.sleep(self.poll)
            fit_wait += time.time() - t1
            if (not self.is_priority) and fit_wait > self.priority_wait:
                self._fetch_and_op(_PRIORITY, 1)
                self.is_priority = True
        if waited:
            self.nr_waits += 1
            self.wait_time += time.time() - t0

    def sample_memory(self):
        """Record the memory available on the node now"""
        _, free_gb = memory_use.get_memory_use()
        if free_gb is not None:
            self.min_free_gb = min(self.min_free_gb, free_gb)

    def finish(self):
        """
        Collective on comm: release everything, free the counters and return
        a dict of statistics for the log.
        """
        self.release()
        self.comm.barrier()
        peak = 0
        if self.enabled and self.comm.Get_rank() == 0:
            peak = int(self.counters.full[_PEAK])
        peak = self.comm.bcast(peak)
        if self.counters is not None:
            self.counters.free()
            self.counters = None
        return {
            "enabled": self.enabled,
            "budget_gb": self.budget / GB,
            "peak_reserved_gb": peak / GB,
            "max_request_gb": self.comm.allreduce(self.max_request, op=MPI.MAX) / GB,
            "wait_time": self.comm.allreduce(self.wait_time),
            "nr_waits": self.comm.allreduce(self.nr_waits),
            "free_gb_at_start": self.free_gb_at_start,
            "min_free_gb": self.comm.allreduce(self.min_free_gb, op=MPI.MIN),
            "bytes_per_particle": self.bytes_per_particle,
        }
