# SOAP: Spherical Overdensity and Aperture Processor

[![DOI](https://joss.theoj.org/papers/10.21105/joss.08252/status.svg)](https://doi.org/10.21105/joss.08252) 

This repository contains programs which can be used to compute
properties of halos in spherical apertures in
[SWIFT](https://swift.strw.leidenuniv.nl/) snapshots.
The resulting output halo catalogues can be read using the
[swiftsimio](https://swiftsimio.readthedocs.io/en/latest/)
python package.

Please cite SOAP using the
[JOSS paper](https://ui.adsabs.harvard.edu/abs/2025JOSS...10.8252M).

## Installation

The code is written in python and uses mpi4py for parallelism. Whichever
install method you use, you will need MPI available so that mpi4py can be
installed.

We recommend cloning the repository, rather than installing SOAP directly from
GitHub with pip. The example parameter files, test scripts, and the scripts used
to generate the documentation are only available in the repository, and the
commands in [Running SOAP](#running-soap) are run from the root of the
repository. If you only want to import SOAP as a library, then it can be
installed with `pip install git+https://github.com/SWIFTSIM/SOAP.git`.

### Quick install (serial HDF5)

SOAP and its dependencies can be installed using the commands
```
git clone https://github.com/SWIFTSIM/SOAP.git
cd SOAP
pip install .
```
This will usually install a serial version of h5py. SOAP will run correctly,
but for large simulations the I/O will be slower.

### Recommended install (parallel HDF5)

For large runs, [parallel h5py](https://docs.h5py.org/en/stable/mpi.html) is
recommended so that I/O is carried out in parallel. This requires an HDF5
library which was itself built with MPI support. h5py must then be built from
source against that library before installing SOAP:
```
pip install mpi4py
export HDF5_MPI="ON"; export CC=mpicc; pip install --no-binary=h5py h5py
git clone https://github.com/SWIFTSIM/SOAP.git
cd SOAP
pip install .
```
If SOAP (and therefore serial h5py) is already installed, then add the flags
`--no-cache-dir` and `--force-reinstall` when reinstalling h5py.

### Optional dependencies

Some properties require additional python packages. These properties are
not computed unless they are explicitly enabled in the parameter file. To
install the packages needed for all of these properties, run
```
pip install ".[extra_properties]"
```

### Installation on COSMA

If you are using the [COSMA system](https://cosma.readthedocs.io/en/latest/),
you can install an SOAP virtual environment by running
`./scripts/cosma_python_env.sh`

## Running SOAP

The commands in this section should be run from the root of the SOAP
repository.

The command `./tests/run_small_volume.sh` will download a small example
simulation and run SOAP on it.
This uses the parameter file at `./tests/small_volume.yml`, and the
resulting catalogue is placed in the `test_output` directory. It also generates the
documentation describing the output file (see [Documentation](#documentation)),
which is written to `documentation/build`.

### Running SOAP with a single command

Running SOAP involves several steps: computing which halo each particle belongs
to (group membership), computing the halo properties, and then compressing the
output. The script `SOAP/run_soap.py` runs all of these steps within a single
MPI job. You must pass the name of the simulation, the snapshot number, the
number of chunks to split the volume into (see
[How halo properties are computed](#how-halo-properties-are-computed)),
and a parameter file. If the run is dark matter only the flag `--dmo` should be
passed. For example:

```
mpirun python -u SOAP/run_soap.py \
       --sim-name=DM_test --snap-nr=18 --chunks=1 --dmo \
       tests/small_volume.yml
```

All of the parallelism in SOAP comes from MPI, and there is no multithreading
within a rank, so you should run one MPI rank per core. Assigning multiple
cores to each rank (e.g. setting `--cpus-per-task` greater than 1 in slurm)
will not speed up the code, and will leave cores idle.

<details>
<summary><b>Running each step separately</b></summary>

For large simulations it can be more efficient to run each step as a separate
job, since they require different amounts of resources (e.g. computing the
halo properties may need more compute nodes than computing the group
membership). The slurm scripts in the `scripts` directory run the steps
separately.

#### Computing halo membership for particles in the snapshot

The first step is to extract the subhalo index for all particles in a
snapshot using an input halo-finder catalogue. The output of this step
consists of the same number of files as the snapshot, with particle halo
indexes written out in the same order as the snapshot.

To run the group membership program you must pass the name of the simulation,
the snapshot number, and a parameter file. For example:

```
snapnum=0077
sim=L1000N0900/DMO_FIDUCIAL
mpirun python SOAP/group_membership.py \
    --sim-name=${sim} --snap-nr=${snapnum} parameter_files/FLAMINGO.yml
```

#### Computing halo properties

The second program, `SOAP/compute_halo_properties.py`, reads the simulation
snapshot and the output from `SOAP/group_membership.py` and uses it to
calculate halo properties. You must pass the same information as for
group membership, and also specify the number of chunks.
If the run is dark matter only the flag `--dmo` should
be passed. For example:

```
snapnum=0077
sim=L1000N0900/DMO_FIDUCIAL
mpirun python -u SOAP/compute_halo_properties.py \
       --sim-name=${sim} --snap-nr=${snapnum} --chunks=1 --dmo \
       parameter_files/FLAMINGO.yml
```

#### Compressing the output

The halo properties catalogue is compressed with
`SOAP/compression/compress_soap_catalogue.py`, and the membership files are
compressed with `SOAP/compression/compress_membership.py`. The script
`SOAP/compression/make_virtual_snapshot.py` can be used to create a virtual
snapshot linking the snapshot and the membership files. For example:

```
mpirun python -u SOAP/compression/compress_soap_catalogue.py \
    ${uncompressed_dir}/halo_properties_${snapnum}.hdf5 \
    ${output_dir}/halo_properties_${snapnum}.hdf5 \
    ${scratch_dir}
mpirun python -u SOAP/compression/compress_membership.py \
    "${uncompressed_dir}/membership_${snapnum}/membership_${snapnum}.{file_nr}.hdf5" \
    "${output_dir}/membership_${snapnum}/membership_${snapnum}.{file_nr}.hdf5"
python SOAP/compression/make_virtual_snapshot.py \
    --virtual-snapshot ${snapshot_dir}/snapshot_${snapnum}.hdf5 \
    --auxiliary-snapshots "${output_dir}/membership_${snapnum}/membership_${snapnum}.{file_nr}.hdf5" \
    --output-file ${output_dir}/snapshot_with_membership_${snapnum}.hdf5
```

See [`SOAP/compression/README.md`](SOAP/compression/README.md) for more details.

</details>

### How halo properties are computed

The simulation volume is split into chunks. Each compute node reads
in the particles in one chunk at a time and calculates the properties
of all halos in that chunk. Therefore when running SOAP the number of
chunks should always be greater than or equal to the number of nodes.
The number of chunks is set with the `--chunks` flag. Ideally it should be
set such that one chunk fills a compute node.

Within a compute node there is one MPI process per core. The particle
data and halo catalogue for the chunk are stored in shared memory.
Each core claims a halo to process, locates the particles in a sphere
around the halo, and calculates the required properties. When all halos
in the chunk have been done the compute node will move on to the next
chunk.

All particle data is stored in unyt arrays internally. On opening the snapshot
a unyt UnitSystem is defined which corresponds to the simulation units. When
particles are read in unyt arrays are created with units based on the
attributes in the snapshot. These units are propagated through the halo
property calculations and used to write the unit attributes in the output.
Comoving quantities are handled by defining a dimensionless unit corresponding
to the expansion factor a.

As each chunk finishes, its halo properties are written to a scratch file in the
directory given by `chunk_dir`; once all chunks are done these are combined into
the final catalogue and then deleted. If a run is interrupted, rerunning it with
the same arguments reuses any scratch files that were completely written rather
than recomputing those chunks.

### Selecting which subhalos to process

By default SOAP calculates properties for every subhalo in the input catalogue.
There are a number of flags which can be used to process only a subset of them.

The `--centrals-only` flag discards satellites, so that only central subhalos are
processed.

Individual subhalos can be selected with the `--halo-indices` flag.
This specifies the index of the required subhalos in the halo catalogue, which is
the quantity written to `InputHalos/HaloCatalogueIndex`.

For larger numbers of subhalos the indices can be listed in a text file, which is
passed with the `--halo-indices-file` flag.
The file must contain one index per line. Blank lines, and anything following a
`#`, are ignored. Duplicate indices are discarded.

### Command line arguments

The arguments listed here are passed on the command line, and cannot be set in
the parameter file.

`SOAP/run_soap.py` accepts the same arguments as `SOAP/compute_halo_properties.py`,
plus `--no-compression` to skip the compression steps, and `--docs DIR` which will
output html documentation describing the catalogue to `DIR` (see
[Documentation](#documentation)).

`SOAP/group_membership.py`:

| Argument | Description |
| --- | --- |
| `config_file` | Name of the yaml parameter file. Required |
| `--sim-name` | Name of the simulation to process |
| `--snap-nr` | Snapshot number to process |
| `--reverse-match` | Reverse the matching of IDs. Use if the default runs out of memory when there are few bound particles. |

`SOAP/compute_halo_properties.py`:

| Argument | Default | Description |
| --- | --- | --- |
| `config_file` | | Name of the yaml parameter file. Required |
| `--sim-name` | | Name of the simulation to process |
| `--snap-nr` | | Snapshot number to process |
| `--chunks` | 1 | Number of chunks to split the volume into. Should be at least the number of compute nodes |
| `--dmo` | off | Run in dark matter only mode, skipping any hydro-only properties |
| `--centrals-only` | off | Only process central halos, discarding satellites. See [Selecting which subhalos to process](#selecting-which-subhalos-to-process) |
| `--skip-named-columns` | off | Don't write `SubgridScheme/NamedColumns` metadata. Only intended for consistency with existing catalogues that lack it. Deprecated, and will be removed in a future version |
| `--halo-indices` | | Only process the listed halo indices. See [Selecting which subhalos to process](#selecting-which-subhalos-to-process) |
| `--halo-indices-file` | | Only process the halo indices listed in the given file. See [Selecting which subhalos to process](#selecting-which-subhalos-to-process) |
| `--max-halos` | 0 (all) | Only process the first N halos in the catalogue. See [Debugging](#debugging) |
| `--record-halo-timings` | off | Record the time taken to process each halo. See [Timing](#timing) |
| `--record-property-timings` | off | Record the time taken to calculate each property. This doubles the size of the output catalogue. See [Timing](#timing) |
| `--reference-snapshot` | | Number of a snapshot which contains all particle types. Used to determine the datasets and units of any particle types which are missing from the snapshot being processed, e.g. stars or black holes at high redshift |
| `--snipshot` / `--snapshot` | auto | Force snipshot or snapshot mode. By default this is determined from the value of `SelectOutput` in the snapshot header |
| `--profile` | 0 | Run with profiling. See [Profiling](#profiling) |
| `--max-ranks-reading` | 32 | Number of MPI ranks per node which read snapshot data. Can be reduced to avoid overloading the file system |
| `--output-parameters` | | Where to write the parameters used by this run, in yaml format |
| `--keep-scratch-files` | off | Don't delete the per-chunk scratch files after the combined output has been written. Mainly useful for testing the restart logic |

### Parameter files

To run either of the programs a parameters file must be passed. This
contains information including the input and output directories,
the halo finder to use, which halo definitions to use, and
which properties to calculate for each halo definition. A description
of all possible fields can be found in
[`parameter_files/README.md`](parameter_files/README.md), alongside a number
of example parameter files. How to specify each of the supported halo finders is
described in [`parameter_files/halo_finders.md`](parameter_files/halo_finders.md).

### Compression

Two types of compression are useful for reducting the size of SOAP output.
The first is lossless compression via GZIP, the second is lossy compression.
For the group membership files we only apply lossless compression. However,
each property in the final SOAP catalogue has a lossy compression filter
associated with it, which are set in `SOAP/property_table.py`. The script 
`SOAP/compression/compress_soap_catalogue.py` will apply both lossy and
lossless compression to SOAP catalogues, and the script
`SOAP/compression/compress_membership.py` will apply lossless compression to
the membership files. Both of these are run automatically by `SOAP/run_soap.py`.

### Documentation

A website describing the SOAP output can be generated using sphinx. The
packages required to build it can be installed with
```
pip install ".[docs]"
```
First run `SOAP/property_table.py` passing the parameter file used to run SOAP
(to get the properties and halo types to include) and a snapshot (to get the
units), e.g.
```
python SOAP/property_table.py parameter_files/COLIBRE_THERMAL.yml \
    /cosma8/data/dp004/colibre/Runs/L0100N0752/Thermal/snapshots/colibre_0127/colibre_0127.hdf5
```
This generates the pages describing the halo types, filters, and properties
which are enabled in the parameter file. If you wish to see all possible
properties then run `python SOAP/property_table.py` without any arguments.
For dark matter only runs pass `--dmo`, so that only the properties and
apertures which are calculated for DMO runs are included.
Then build the website with
```
sphinx-build -b html documentation documentation/build
```
and open `documentation/build/index.html` in a browser.

### Slurm scripts for running on COSMA

The files in the `scripts` directory are made for running on cosma.
All scripts should be run from the base SOAP directory.

The scripts are intended to be run as array jobs where the job array indexes determine
which snapshots to process. In order to reduce duplication only one script is provided per simulation
box size and resolution. The simulation to process is specified by setting
the job name with the slurm sbatch -J flag.

Many of the scripts only set `--nodes`, `--cpus-per-task=1`, and `--exclusive`,
which works on cosma8 because slurm then automatically sets
`--ntasks-per-node=128`. On other systems you may need to set
`--ntasks-per-node` to the number of cores per node explicitly.

## Modifying the code

You can install an editable version of SOAP by cloning this repository and
following the [installation](#installation) steps above, but replacing the
final command with
```
pip install -e ".[test]"
```
This also installs the optional dependencies required to run the tests.

The property calculations are defined in the following files in the `SOAP/particle_selection` directory:

  * Properties of particles in subhalos `subhalo_properties.py`
  * Properties of particles in spherical apertures `aperture_properties.py`
  * Properties of particles in projected apertures `projected_aperture_properties.py`
  * Properties of particles in spheres of a specified overdensity `SO_properties.py`

Adding new quantities to already defined SOAP apertures is relatively easy. There are five steps.

  * Start by adding an entry to `SOAP/property_table.py`. Here we store all the properties of the quantities (name, type, unit etc.) All entries in this table are checked with unit tests and added to the documentation. Adding your quantity here will make sure the code and the documentation are in line with each other.
  * Next you have to add the quantity to the type of aperture you want it to be calculated for (`aperture_properties.py`, `SO_properties.py`, `subhalo_properties.py`, or `projected_aperture_properties.py`). In all these files there is a class named `property_list` which defines the subset of all properties that are calculated for this specific aperture.
  * To calculate your quantity you have to define a `@lazy_property` with the same name in the `XXParticleData` class in the same file. There should be a lot of examples of different quantities that are already calculated. An important thing to note is that fields that are used for multiple calculations should have their own `@lazy_property` to avoid loading things multiple times, so check if the things that you need are already there.
  * Add the property to the parameter file.
  * At this point everything should now work. To test the newly added quantities you can run a unit test using `pytest -W error tests/test_{NAME_OF_FILE}.py`. This checks whether the code crashes, and whether there are problems with units and overflows. This should make sure that SOAP never crashes while calculating the new properties.

If your property is expensive to compute, or requires additional dependencies,
set `opt_in_reason` in its `SOAP/property_table.py` entry to a short (20
characters or less) reason. It will then only be calculated if it is explicitly
enabled in the parameter file. Any additional dependencies must be imported
within the `@lazy_property`, not at the top of the file, and added to the
`extra_properties` section of `pyproject.toml`.

If SOAP does crash while evaluating your new property it will try to
output the ID of the halo it was processing when it crashed. Then you
can re-run that halo on a single MPI rank in the python debugger as
described in the debugging section below.

### Tests

The directory `tests` contains a number of unit tests for SOAP, some of which
require MPI. They require the optional dependency `pytest-mpi`, and can be run with

```
cd tests
pytest -m "not mpi" -W error; mpirun -np 4 pytest -m mpi --with-mpi -W error
```

The scripts in `tests/FLAMINGO` and `tests/COLIBRE` run SOAP on a few
halos from the FLAMINGO/COLIBRE simulations. These tests rely on data
stored on COSMA, and therefore cannot be run from other systems.

### Debugging

For debugging it might be helpful to run on one MPI rank in the python debugger
and reduce the run time by limiting the number of halo to process with the
`--max-halos` flag:
```
python3 -Werror -m pdb ./compute_halo_properties.py --max-halos=10 ...
```
This works with OpenMPI at least, which will run single rank jobs without using
mpirun.

The `-Werror` flag is useful for making pdb stop on warnings. E.g. division by
zero in the halo property calculations will be caught.

If SOAP crashes while processing a particular halo it will try to report the
index of that halo, which can then be re-run on its own with the
`--halo-indices` flag, e.g.
```
python3 -Werror -m pdb ./compute_halo_properties.py --halo-indices 1 2 3 ...
```

### Timing

The flag `--record-halo-timings` can be passed to record the total amount of time
spent calculating properties for subhalos of different masses, and can be useful for
identifying what objects/apertures are dominating the SOAP runtime. The flag
`--record-property-timings` can be passed to record the amount of time spent
calculating each property for each subhalo. Note that this will double the size
of the final output catalogue. The timings can be analysed with the script
`misc/plot_times.py`.

### Profiling

The code can be profiled by running with the `--profile` flag, which uses the
python cProfile module. Use `--profile=1` to profile MPI rank zero only or
`--profile=2` to generate profiles for all ranks. This will generate files
profile.N.txt with a text summary and profile.N.dat with data which can be
loaded into profiling tools.

The profile can be visualized with snakeviz, for example. Usage on Cosma with
x2go or VNC:
```
pip install snakeviz --user
snakeviz -b "firefox -no-remote %s" ./profile.0.dat
```

