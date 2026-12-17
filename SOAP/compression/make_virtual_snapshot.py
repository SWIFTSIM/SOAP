#!/bin/env python

import os.path
import h5py
import shutil
import numpy as np


class SafeDict(dict):
    def __missing__(self, key):
        # Return the key back in braces so it remains in the string
        return "{" + key + "}"


def update_vds_paths(dset, modify_function):
    """
    Modify the virtual paths of the specified dataset

    Note that querying the source dataspace and selection does not appear
    to work (invalid pointer error from h5py) so here we assume that we're
    referencing all of the source dataspace, which is correct for SWIFT
    snapshots.

    dset:            a h5py.Dataset object
    modify_function: a function which takes the old path as its argument and
                     returns the new path
    """

    # Choose a temporary path for the new virtual dataset
    path = dset.name
    tmp_path = dset.name + ".__tmp__"

    # Build the creation property list for the new dataset
    plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    for vs in dset.virtual_sources():
        bounds = vs.vspace.get_select_bounds()
        if bounds is not None:
            lower, upper = bounds
            size = np.asarray(upper, dtype=int) - np.asarray(lower, dtype=int) + 1
            src_space = h5py.h5s.create_simple(tuple(size))
            new_name = modify_function(vs.file_name)
            plist.set_virtual(
                vs.vspace, new_name.encode(), vs.dset_name.encode(), src_space
            )

    # Create the new dataset
    tmp_dset = h5py.h5d.create(
        dset.file["/"].id,
        tmp_path.encode(),
        dset.id.get_type(),
        dset.id.get_space(),
        dcpl=plist,
    )
    tmp_dset = h5py.Dataset(tmp_dset)
    for attr_name in dset.attrs:
        tmp_dset.attrs[attr_name] = dset.attrs[attr_name]

    # Rename the new dataset
    f = dset.file
    del f[path]
    f[path] = f[tmp_path]
    del f[tmp_path]


def copy_attributes(src, dst):
    """
    Copy the attributes of HDF5 object src to dst, keeping their data types
    """
    for name in src.attrs:
        dtype = src.attrs.get_id(name).dtype
        dst.attrs.create(name, src.attrs[name], dtype=dtype)


def copy_group(src, dst_parent, name):
    """
    Recursively copy the HDF5 group src to dst_parent[name], including its
    attributes, datasets, subgroups and soft links.

    We don't use h5py's Group.copy() (H5Ocopy), since copying groups with
    many variable length string attributes (e.g. the SWIFT Parameters group,
    which has its attributes in dense storage) can segfault in HDF5 1.12.3.
    """
    dst = dst_parent.create_group(name)
    copy_attributes(src, dst)
    for key in src:
        link = src.get(key, getlink=True)
        if isinstance(link, h5py.SoftLink):
            dst[key] = h5py.SoftLink(link.path)
        elif isinstance(src[key], h5py.Group):
            copy_group(src[key], dst, key)
        else:
            dset = src[key]
            dst.create_dataset(
                key,
                data=dset[()],
                dtype=dset.dtype,
                chunks=dset.chunks,
                # Passing maxshape makes h5py chunk the dataset
                maxshape=dset.maxshape if dset.chunks is not None else None,
                compression=dset.compression,
                compression_opts=dset.compression_opts,
                shuffle=dset.shuffle,
                fletcher32=dset.fletcher32,
                scaleoffset=dset.scaleoffset,
                fillvalue=dset.fillvalue,
            )
            copy_attributes(dset, dst[key])


def make_virtual_snapshot(
    snapshot,
    auxiliary_snapshots,
    output_file,
    absolute_paths=False,
    discard_duplicate_datasets=False,
):
    """
    Given a snapshot and auxiliary files, create
    a new virtual snapshot with all datasets combine.

    snapshot: Path to the snapshot file. This can either be a SWIFT virtual
        file (distributed output) or a single file containing all the
        particle data (serial output)
    auxiliary_snapshots: List of auxiliary file patterns. For chunked
        auxiliary files the pattern must contain {file_nr}. For a single
        auxiliary file pass the filename without {file_nr}
    output_file: Path to the output virtual snapshot
    absolute_paths: If True, use absolute paths; if False, use relative paths
    """

    # Check whether the input snapshot is a virtual file (distributed output)
    # or a single file containing all the particle data (serial output)
    with h5py.File(snapshot, "r") as infile:
        is_virtual = infile["Header"].attrs.get("Virtual", [1])[0] == 1

    if is_virtual:
        # Copy the input virtual snapshot to the output
        shutil.copyfile(snapshot, output_file)

        # Open the output file
        outfile = h5py.File(output_file, "r+")
    else:
        # Avoid copying the particle data by creating virtual datasets
        # which link to the input snapshot
        outfile = h5py.File(output_file, "w")
        with h5py.File(snapshot, "r") as infile:
            for k, v in infile.attrs.items():
                outfile.attrs[k] = v
            for name in infile:
                # Keep soft links (e.g. GasParticles -> PartType0) as links
                link = infile.get(name, getlink=True)
                if isinstance(link, h5py.SoftLink):
                    outfile[name] = h5py.SoftLink(link.path)
                    continue
                # Copy groups with metadata
                if not name.startswith("PartType"):
                    copy_group(infile[name], outfile, name)
                    continue
                group = outfile.create_group(name)
                for k, v in infile[name].attrs.items():
                    group.attrs[k] = v
                for dset_name, dset in infile[name].items():
                    layout = h5py.VirtualLayout(shape=dset.shape, dtype=dset.dtype)
                    layout[...] = h5py.VirtualSource(dset)
                    vdset = group.create_virtual_dataset(dset_name, layout)
                    for k, v in dset.attrs.items():
                        vdset.attrs[k] = v

    # Calculate directories for path updates
    abs_snapshot_dir = os.path.abspath(os.path.dirname(snapshot))
    abs_auxiliary_dirs = [
        os.path.abspath(os.path.dirname(aux.format(file_nr=0)))
        for aux in auxiliary_snapshots
    ]
    abs_output_dir = os.path.abspath(os.path.dirname(output_file))

    if absolute_paths:
        snapshot_dir = abs_snapshot_dir
        auxiliary_dirs = abs_auxiliary_dirs
    else:
        snapshot_dir = os.path.relpath(abs_snapshot_dir, abs_output_dir)
        auxiliary_dirs = [
            os.path.relpath(aux_dir, abs_output_dir) for aux_dir in abs_auxiliary_dirs
        ]

    # Create path replacement functions
    def make_replace_path(target_dir):
        def replace_path(old_path):
            basename = os.path.basename(old_path)
            return os.path.join(target_dir, basename)

        return replace_path

    replace_snapshot_path = make_replace_path(snapshot_dir)
    auxiliary_path_replacers = [make_replace_path(d) for d in auxiliary_dirs]

    all_auxiliary_datasets = {}

    for aux_index, auxiliary in enumerate(auxiliary_snapshots):

        # Check which datasets exist in the auxiliary files
        # and store their attributes and datatype
        filename = auxiliary.format(file_nr=0)
        dset_attrs = {}
        dset_dtype = {}
        with h5py.File(filename, "r") as infile:
            for ptype in range(7):
                if not f"PartType{ptype}" in infile:
                    continue
                dset_attrs[f"PartType{ptype}"] = {}
                dset_dtype[f"PartType{ptype}"] = {}
                for dset in infile[f"PartType{ptype}"].keys():
                    attrs = dict(infile[f"PartType{ptype}/{dset}"].attrs)
                    dtype = infile[f"PartType{ptype}/{dset}"].dtype

                    # Some auxiliary files are missing these attributes
                    if not "Value stored as physical" in attrs:
                        print(f"Setting comoving attrs for PartType{ptype}/{dset}")
                        attrs["Value stored as physical"] = [1]
                        attrs["Property can be converted to comoving"] = [0]

                    # Add a flag that these datasets are stored in the auxiliary files
                    attrs["auxiliary file"] = [1]

                    # Store the values we need for later
                    dset_attrs[f"PartType{ptype}"][dset] = attrs
                    dset_dtype[f"PartType{ptype}"][dset] = dtype

                    # Check we don't have this dataset in any of the other auxiliary files
                    dset_path = f"PartType{ptype}/{dset}"
                    if dset_path in all_auxiliary_datasets:
                        other_file = all_auxiliary_datasets[f"PartType{ptype}/{dset}"]
                        raise ValueError(
                            f"{dset_path} is in {auxiliary} and {other_file}"
                        )
                    all_auxiliary_datasets[dset_path] = auxiliary

            # Copy over the named column values, handling the case where we have
            # dataset names that already exist in the original snapshot
            for dset in infile.get("SubgridScheme/NamedColumns", []):
                outfile_named_cols = outfile["SubgridScheme/NamedColumns"]
                if dset in outfile_named_cols:
                    if discard_duplicate_datasets:
                        del outfile_named_cols[dset]
                    else:
                        outfile.move(
                            f"SubgridScheme/NamedColumns/{dset}",
                            f"SubgridScheme/NamedColumns/{dset}_snap",
                        )
                outfile_named_cols.create_dataset(
                    dset,
                    data=infile[f"SubgridScheme/NamedColumns/{dset}"],
                )

        # Loop over input auxiliary files to get dataset shapes
        file_nr = 0
        filenames = []
        shapes = []
        counts = []
        while True:
            filename = auxiliary.format(file_nr=file_nr)
            if os.path.exists(filename):
                filenames.append(filename)
                with h5py.File(filename, "r") as infile:
                    shape = {}
                    count = {}
                    for ptype in range(7):
                        if f"PartType{ptype}" not in dset_attrs:
                            continue
                        shape[f"PartType{ptype}"] = {}
                        # Get the shape for each dataset
                        for dset in dset_attrs[f"PartType{ptype}"]:
                            s = infile[f"PartType{ptype}/{dset}"].shape
                            shape[f"PartType{ptype}"][dset] = s
                        # Get the number of particles in this chunk file
                        count[f"PartType{ptype}"] = s[0]
                    shapes.append(shape)
                    counts.append(count)
            else:
                break
            file_nr += 1
            # Serial output, so there is only a single auxiliary file
            if "{file_nr}" not in auxiliary:
                break
        if file_nr == 0:
            raise IOError(f"Failed to find files matching: {auxiliary}")

        # Loop over particle types in the output
        for ptype in range(7):
            if f"PartType{ptype}" not in dset_attrs:
                continue

            # Create virtual layout for new datasets
            layouts = {}
            nr_parts = sum([count[f"PartType{ptype}"] for count in counts])
            for dset in dset_attrs[f"PartType{ptype}"]:
                full_shape = list(shapes[0][f"PartType{ptype}"][dset])
                full_shape[0] = nr_parts
                full_shape = tuple(full_shape)
                dtype = dset_dtype[f"PartType{ptype}"][dset]
                layouts[dset] = h5py.VirtualLayout(shape=full_shape, dtype=dtype)

            # Loop over input files
            offset = 0
            for filename, count, shape in zip(filenames, counts, shapes):
                n_part = count[f"PartType{ptype}"]
                for dset in dset_attrs[f"PartType{ptype}"]:
                    layouts[dset][offset : offset + n_part] = h5py.VirtualSource(
                        filename,
                        f"PartType{ptype}/{dset}",
                        shape=shape[f"PartType{ptype}"][dset],
                    )
                offset += n_part

            # Create the virtual datasets, renaming datasets if they
            # already exist in the snapshot
            for dset, attrs in dset_attrs[f"PartType{ptype}"].items():
                if f"PartType{ptype}/{dset}" in outfile:
                    if discard_duplicate_datasets:
                        del outfile[f"PartType{ptype}/{dset}"]
                    else:
                        outfile.move(
                            f"PartType{ptype}/{dset}", f"PartType{ptype}/{dset}_snap"
                        )
                outfile.create_virtual_dataset(
                    f"PartType{ptype}/{dset}", layouts[dset], fillvalue=-999
                )
                for k, v in attrs.items():
                    outfile[f"PartType{ptype}/{dset}"].attrs[k] = v

                # Update paths for this newly created auxiliary dataset
                update_vds_paths(
                    outfile[f"PartType{ptype}/{dset}"],
                    auxiliary_path_replacers[aux_index],
                )

                # Copy GroupNr_bound to HaloCatalogueIndex, since
                # that is the name in SOAP
                if dset == "GroupNr_bound":
                    outfile.create_virtual_dataset(
                        f"PartType{ptype}/HaloCatalogueIndex",
                        layouts["GroupNr_bound"],
                        fillvalue=-999,
                    )
                    for k, v in outfile[f"PartType{ptype}/GroupNr_bound"].attrs.items():
                        outfile[f"PartType{ptype}/HaloCatalogueIndex"].attrs[k] = v

                    # Update paths for HaloCatalogueIndex too
                    update_vds_paths(
                        outfile[f"PartType{ptype}/HaloCatalogueIndex"],
                        auxiliary_path_replacers[aux_index],
                    )

    # Update paths for all original snapshot datasets
    for ptype in range(7):
        ptype_name = f"PartType{ptype}"
        if ptype_name in outfile:
            for dset_name in list(outfile[ptype_name].keys()):
                dset = outfile[f"{ptype_name}/{dset_name}"]
                if dset.is_virtual:
                    # Check if this is an auxiliary dataset (skip those, already handled)
                    if dset.attrs.get("auxiliary file", [0])[0] != 1:
                        # This is an original snapshot dataset
                        update_vds_paths(dset, replace_snapshot_path)

    # Done
    outfile.close()


if __name__ == "__main__":

    import argparse

    # For description of parameters run the following: $ python make_virtual_snapshot.py --help
    parser = argparse.ArgumentParser(
        description=(
            "Link SWIFT snapshots with SWIFT auxiliary snapshots (snapshot-like "
            "files with the same number of particles in the same order as the "
            "snapshot, but with less metadata), such as the SOAP memberships. "
            "Works with both distributed snapshots (a virtual file linking to "
            "chunk files) and single file snapshots."
        )
    )
    parser.add_argument(
        "--virtual-snapshot",
        type=str,
        required=True,
        help=(
            "Name of the SWIFT snapshot file, e.g. snapshot_{snap_nr:04}.hdf5. "
            "This can be a virtual file (distributed output) or a single file "
            "containing all the particle data (serial output)"
        ),
    )
    parser.add_argument(
        "--auxiliary-snapshots",
        type=str,
        nargs="+",
        required=True,
        help=(
            "One or more format strings for auxiliary files. For chunked files "
            "include {file_nr}, e.g. membership_{snap_nr:04}.{file_nr}.hdf5. "
            "For a single file omit {file_nr}, e.g. membership_{snap_nr:04}.hdf5. "
            "Multiple sets of auxiliary files can be passed (e.g. membership and xray)"
        ),
    )
    parser.add_argument(
        "--output-file",
        type=str,
        required=True,
        help="Name of the virtual snapshot to create, e.g. membership_{snap_nr:04}.hdf5",
    )
    parser.add_argument(
        "--snap-nr",
        type=int,
        required=False,
        default=-1,
        help="Snapshot number (default: -1). Not required if snap_nr is present in filenames passed.",
    )
    parser.add_argument(
        "--absolute-paths",
        action="store_true",
        help="Use absolute paths in the virtual dataset",
    )
    parser.add_argument(
        "--discard-duplicate-datasets",
        action="store_true",
        help=(
            "This flag determines the behaviour when a dataset exists in both the original snapshot "
            "and the auxiliary file. By default the virtual file will rename the original snapshot "
            "dataset as {dataset_name}_snap. If this flag is passed then the dataset from the original "
            "snapshot will not be linked to"
        ),
    )
    args = parser.parse_args()

    print(f"Creating virtual snapshot")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    # Substitute snap number
    virtual_snapshot = args.virtual_snapshot.format(snap_nr=args.snap_nr)
    output_file = args.output_file.format(snap_nr=args.snap_nr)

    # We don't want to replace {file_nr} for auxiliary snapshots
    auxiliary_snapshots = [
        filename.format_map(SafeDict({"snap_nr": args.snap_nr}))
        for filename in args.auxiliary_snapshots
    ]

    # Make a new virtual snapshot with group info
    make_virtual_snapshot(
        virtual_snapshot,
        auxiliary_snapshots,
        output_file,
        absolute_paths=args.absolute_paths,
        discard_duplicate_datasets=args.discard_duplicate_datasets,
    )

    print(f"Done!")
