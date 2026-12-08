#!/bin/env python

import numpy as np
import pytest
import unyt
from mpi4py import MPI

import SOAP.group_membership as group_membership

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()
comm_size = comm.Get_size()


class FakeSnapshot:
    """
    Stands in for a phdf5.MultiFile. Returns the given particle IDs and
    stores whatever would have been written to the membership files.
    """

    def __init__(self, ids):
        self.ids = ids
        self.output = {}

    def read(self, names, ptype):
        return {"ParticleIDs": self.ids[ptype]}

    def get_elements_per_file(self, name, group):
        return None

    def write(self, output, elements_per_file, filenames, mode, group, attrs):
        self.output[group] = {k: np.asarray(v).copy() for k, v in output.items()}


@pytest.mark.mpi
def test_reverse_match(monkeypatch):
    """
    Check that matching bound IDs to snapshot IDs (--reverse-match) gives
    exactly the same membership as matching snapshot IDs to bound IDs.
    """
    # Unit attributes need a unit registry from a real snapshot
    monkeypatch.setattr(
        group_membership.swift_units, "attributes_from_units", lambda *a, **k: {}
    )

    # Snapshot particles of several types, with IDs unique across all types
    # and ranks. PartType6 is included since it is skipped when reversing.
    ptypes = ("PartType0", "PartType1", "PartType6")
    n_local = 2000
    all_ids = np.arange(comm_size * len(ptypes) * n_local, dtype=np.int64) * 7 + 3
    np.random.default_rng(0).shuffle(all_ids)
    local_ids = all_ids.reshape(comm_size, len(ptypes), n_local)[comm_rank]
    ids = {ptype: local_ids[i] for i, ptype in enumerate(ptypes)}

    # Bound particles are a small subset drawn from the gas and dark matter,
    # so most bound IDs are not of the type being processed. They are
    # unevenly distributed, and some ranks have none.
    rng = np.random.default_rng(1234 + comm_rank)
    nr_bound = 50 * (comm_rank % 3)
    ids_bound = rng.choice(
        np.concatenate([ids["PartType0"], ids["PartType1"]]), nr_bound, replace=False
    )
    grnr_bound = rng.integers(0, 20, nr_bound).astype(np.int32)
    rank_bound = rng.integers(0, 100, nr_bound).astype(np.int32)
    potential_energies = unyt.unyt_array(
        -rng.random(nr_bound).astype(np.float32), "km**2/s**2"
    )

    output = {}
    for reverse_match in (False, True):
        snap = FakeSnapshot(ids)
        for ptype in ptypes:
            group_membership.process_particle_type(
                ptype,
                snap,
                ids_bound,
                grnr_bound,
                rank_bound,
                potential_energies,
                [],
                None,
                True,
                "unused",
                reverse_match,
            )
        output[reverse_match] = snap.output

    # Every dataset must be identical between the two modes
    for ptype in ptypes:
        for name, value in output[False][ptype].items():
            assert np.array_equal(value, output[True][ptype][name]), (ptype, name)

    # Every bound particle must have been assigned, and nothing else
    nr_assigned = sum(
        np.sum(output[True][ptype]["GroupNr_bound"] >= 0) for ptype in ptypes
    )
    assert comm.allreduce(nr_assigned) == comm.allreduce(nr_bound)
    assert np.all(output[True]["PartType6"]["GroupNr_bound"] == -1)


# Run with:
# mpirun -np 4 pytest -m mpi --with-mpi tests/test_group_membership_reverse_match.py
