"""
Test creating a virtual snapshot from a single file (serial output) snapshot.

The metadata groups of a single file snapshot are copied into the virtual
snapshot. SWIFT's Parameters group has hundreds of variable length string
attributes, which are stored in dense storage. Copying such groups with
H5Ocopy can segfault in HDF5 1.12.3, so they are copied object by object.
"""

import h5py
import numpy as np

from SOAP.compression.make_virtual_snapshot import make_virtual_snapshot

NR_PARTS = 100
NR_PARAMETERS = 600


def make_single_file_snapshot(filename):
    with h5py.File(filename, "w") as f:
        header = f.create_group("Header")
        header.attrs["Virtual"] = np.array([0], dtype=np.int32)
        header.attrs["NumFilesPerSnapshot"] = np.array([1], dtype=np.int32)
        header.attrs["NumPart_Total"] = np.array([NR_PARTS, 0], dtype=np.uint64)
        # Fixed length string attribute
        header.attrs["RunName"] = np.bytes_(b"test_run")

        # Many variable length string attributes, so they're in dense storage
        params = f.create_group("Parameters")
        vlen_str = h5py.string_dtype()
        for i in range(NR_PARAMETERS):
            params.attrs.create(f"Section:param_{i:03d}", f"value {i}", dtype=vlen_str)

        # Nested group containing datasets with attributes
        cells = f.create_group("Cells")
        cells.create_dataset("Centres", data=np.random.random((8, 3)))
        counts = cells.create_group("Counts")
        counts.create_dataset("PartType0", data=np.arange(8, dtype=np.int32))
        counts["PartType0"].attrs["Description"] = "Number of particles"

        gas = f.create_group("PartType0")
        gas.attrs["NumberOfParticles"] = np.array([NR_PARTS])
        gas.create_dataset("Masses", data=np.arange(NR_PARTS, dtype=np.float32))
        gas["Masses"].attrs["Description"] = "Masses"
        f["GasParticles"] = h5py.SoftLink("/PartType0")


def make_membership_file(filename):
    with h5py.File(filename, "w") as f:
        gas = f.create_group("PartType0")
        groupnr = gas.create_dataset(
            "GroupNr_bound", data=np.arange(NR_PARTS, dtype=np.int32) - 10
        )
        groupnr.attrs["Description"] = "Index of halo"
        groupnr.attrs["Value stored as physical"] = [1]
        groupnr.attrs["Property can be converted to comoving"] = [0]


def assert_same_attributes(a, b):
    assert set(a.attrs) == set(b.attrs), a.name
    for name in a.attrs:
        assert a.attrs.get_id(name).dtype == b.attrs.get_id(name).dtype, name
        assert np.array_equal(np.asarray(a.attrs[name]), np.asarray(b.attrs[name]))


def assert_same_group(a, b):
    assert_same_attributes(a, b)
    assert set(a) == set(b), a.name
    for key in a:
        if isinstance(a[key], h5py.Group):
            assert_same_group(a[key], b[key])
        else:
            assert_same_attributes(a[key], b[key])
            assert a[key].dtype == b[key].dtype
            assert np.array_equal(a[key][()], b[key][()])


def test_single_file_virtual_snapshot(tmp_path):
    snapshot = str(tmp_path / "snap_0000.hdf5")
    membership = str(tmp_path / "membership_0000.hdf5")
    output = str(tmp_path / "virtual_0000.hdf5")
    make_single_file_snapshot(snapshot)
    make_membership_file(membership)

    make_virtual_snapshot(snapshot, [membership], output)

    with h5py.File(snapshot, "r") as snap, h5py.File(output, "r") as virtual:
        # Metadata groups are copied exactly, including attribute data types
        for name in ["Header", "Parameters", "Cells"]:
            assert_same_group(snap[name], virtual[name])
        assert len(virtual["Parameters"].attrs) == NR_PARAMETERS

        # Soft links are kept as links
        link = virtual.get("GasParticles", getlink=True)
        assert isinstance(link, h5py.SoftLink)
        assert link.path == "/PartType0"

        # Particle data from the snapshot and membership file are virtual
        gas = virtual["PartType0"]
        assert gas["Masses"].is_virtual
        assert np.array_equal(gas["Masses"][:], snap["PartType0/Masses"][:])
        assert gas["GroupNr_bound"].is_virtual
        assert np.array_equal(
            gas["GroupNr_bound"][:], np.arange(NR_PARTS, dtype=np.int32) - 10
        )
        assert np.array_equal(gas["HaloCatalogueIndex"][:], gas["GroupNr_bound"][:])
