#!/bin/env python

"""
setup_soap.py

Set up SOAP for a COLIBRE run: write the SOAP parameter file and the script
used to run SOAP into <run_dir>/SOAP-HBT.

Usage: python scripts/COLIBRE/setup_soap.py <run_dir>

  <run_dir>  The simulation directory. The simulation must have been cleaned
             up with clean_run.sh (so the snapshots are in <run_dir>/snapshots
             and the FOF catalogues in <run_dir>/fof).

This writes <run_dir>/SOAP-HBT/parameters.yml, using
parameter_files/COLIBRE_THERMAL.yml or parameter_files/COLIBRE_HYBRID.yml (if
the run used the hybrid AGN model, i.e. used_parameters.yml has a SPINJETAGN
section), with the input and output locations set for this run. If the run
wrote single-file snapshots (colibre_NNNN/colibre_NNNN.hdf5 rather than
colibre_NNNN/colibre_NNNN.0.hdf5, ...) the snapshot and membership filenames
are set to single files. If the parameter file already exists it is not
changed, so that all the outputs of a simulation are processed with the same
parameters.

It also writes <run_dir>/SOAP-HBT/run_soap.sh, from
scripts/COLIBRE/run_soap_template.sh. This is rewritten every time, so rerun
this script after updating SOAP. Run <run_dir>/SOAP-HBT/run_soap.sh to submit
the SOAP jobs (see the comments at the top of that file).
"""

import glob
import os
import stat
import sys

# Directory for temporary files
SCRATCH_DIR = f"/snap8/scratch/dp004/{os.environ['USER']}/SOAP-tmp"

SOAP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def error(message):
    print(message)
    sys.exit(1)


def has_single_file_snapshots(run_dir):
    """
    Return True if the snapshots are single files (colibre_NNNN.hdf5) and
    False if they are split over several files (colibre_NNNN.0.hdf5, ...).
    Multi-file snapshots also have a virtual file colibre_NNNN.hdf5, so the
    check is whether file 0 exists. The first snapshot directory is used.
    """
    snap_dirs = sorted(glob.glob(os.path.join(run_dir, "snapshots", "colibre_[0-9][0-9][0-9][0-9]")))
    if len(snap_dirs) == 0:
        error(f"No snapshot directories found in {run_dir}/snapshots")
    name = os.path.basename(snap_dirs[0])
    if os.path.exists(os.path.join(snap_dirs[0], f"{name}.0.hdf5")):
        return False
    if os.path.exists(os.path.join(snap_dirs[0], f"{name}.hdf5")):
        return True
    error(f"No snapshot files found in {snap_dirs[0]}")


def write_parameter_file(template, filename, sim_dir, single_file):
    """
    Copy the template parameter file, setting the input and output locations.
    The SOAP output is written to <sim_dir>/<sim_name>/SOAP-HBT. If
    single_file is True the snapshot and membership filenames are set to
    single files (without {file_nr}).
    """
    with open(template) as f:
        text = f.read()

    scratch_dir = os.path.join(SCRATCH_DIR, sim_dir.lstrip("/"))
    replacements = [
        ("  sim_dir: ", f"  sim_dir: {sim_dir}"),
        ("  output_dir: ", f"  output_dir: {sim_dir}"),
        ("  scratch_dir: ", f"  scratch_dir: {scratch_dir}"),
    ]
    lines = text.splitlines()
    for prefix, new_line in replacements:
        matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(matches) != 1:
            error(f"Expected one line starting with '{prefix}' in {template}")
        lines[matches[0]] = new_line
    text = "\n".join(lines) + "\n"

    # Write the outputs directly to SOAP-HBT (run_soap.py compresses them in
    # place), and create a virtual snapshot linking the snapshot and membership
    membership = (
        '  filename: "{output_dir}/{sim_name}/SOAP_uncompressed/'
        'membership_{snap_nr:04d}/membership_{snap_nr:04d}.{file_nr}.hdf5"\n'
    )
    properties = (
        '  filename: "{output_dir}/{sim_name}/SOAP_uncompressed/'
        'halo_properties_{snap_nr:04d}.hdf5"\n'
    )
    virtual = (
        '  virtual_snapshot_filename: "{output_dir}/{sim_name}/SOAP-HBT/'
        'colibre_with_SOAP_membership_{snap_nr:04d}.hdf5"\n'
    )
    for line in [membership, properties]:
        if text.count(line) != 1:
            error(f"Expected one line '{line.strip()}' in {template}")
    text = text.replace(membership, membership.replace("SOAP_uncompressed", "SOAP-HBT") + virtual)
    text = text.replace(properties, properties.replace("SOAP_uncompressed", "SOAP-HBT"))

    if single_file:
        snapshot = (
            '  filename: "{sim_dir}/{sim_name}/snapshots/'
            'colibre_{snap_nr:04d}/colibre_{snap_nr:04d}.{file_nr}.hdf5"\n'
        )
        membership = membership.replace("SOAP_uncompressed", "SOAP-HBT")
        for line in [snapshot, membership]:
            if text.count(line) != 1:
                error(f"Expected one line '{line.strip()}' in {template}")
            text = text.replace(line, line.replace(".{file_nr}.hdf5", ".hdf5"))

    with open(filename, "w") as f:
        f.write(text)


def write_run_script(filename, run_dir, sim_name):
    """Copy the template run script, filling in the locations for this run"""
    with open(os.path.join(SOAP_DIR, "scripts", "COLIBRE", "run_soap_template.sh")) as f:
        text = f.read()
    for placeholder, value in [
        ("@SOAP_DIR@", SOAP_DIR),
        ("@RUN_DIR@", run_dir),
        ("@SIM_NAME@", sim_name),
    ]:
        text = text.replace(placeholder, value)
    with open(filename, "w") as f:
        f.write(text)
    os.chmod(filename, os.stat(filename).st_mode | stat.S_IXUSR)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    run_dir = os.path.abspath(sys.argv[1])
    sim_dir, sim_name = os.path.split(run_dir)
    soap_dir = os.path.join(run_dir, "SOAP-HBT")
    parameter_file = os.path.join(soap_dir, "parameters.yml")

    for f in ["used_parameters.yml", "snapshots", "fof"]:
        if not os.path.exists(os.path.join(run_dir, f)):
            error(f"{run_dir}/{f} not found. Has clean_run.sh been run?")

    if os.path.exists(parameter_file):
        print(f"{parameter_file} already exists, so it has not been changed")
    else:
        with open(os.path.join(run_dir, "used_parameters.yml")) as f:
            hybrid = any(line.startswith("SPINJETAGN:") for line in f)
        model = "HYBRID" if hybrid else "THERMAL"
        template = os.path.join(SOAP_DIR, "parameter_files", f"COLIBRE_{model}.yml")
        single_file = has_single_file_snapshots(run_dir)
        os.makedirs(soap_dir, exist_ok=True)
        write_parameter_file(template, parameter_file, sim_dir, single_file)
        print(f"Created {parameter_file} from {template}")
    os.makedirs(os.path.join(soap_dir, "logs"), exist_ok=True)

    run_script = os.path.join(soap_dir, "run_soap.sh")
    write_run_script(run_script, run_dir, sim_name)
    print(f"Created {run_script}")
    print("To submit the SOAP jobs for all the snapshots, run")
    print(f"  {run_script}")
    print("or pass the outputs to process, e.g. for z=0 only")
    print(f"  {run_script} 127")


if __name__ == "__main__":
    main()
