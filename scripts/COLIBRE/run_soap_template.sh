#!/bin/bash -l
#
# Run all the steps of SOAP (group membership, halo properties, compression,
# virtual snapshot) for outputs of a COLIBRE run.
#
# This is a template: scripts/COLIBRE/setup_soap.py copies it to
# <run_dir>/SOAP-HBT/run_soap.sh, filling in the locations below. Run that copy
# directly (not with sbatch) to submit the jobs, one job array task per output:
#
#   ./run_soap.sh            all the outputs labelled "Snapshot" in output_list.txt
#   ./run_soap.sh 127        output 127 (z=0)
#   ./run_soap.sh 92,127     outputs 92 and 127
#   ./run_soap.sh 90-100     outputs 90 to 100
#
# Outputs which HBT-HERONS has not completed, or which SOAP has already
# completed (the virtual snapshot exists and is read-only), are skipped. More outputs can be processed later by running it
# again.
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH -J SOAP-@SIM_NAME@
#SBATCH -o @RUN_DIR@/SOAP-HBT/logs/soap_%a.%A.out
#SBATCH -p cosma8
#SBATCH -A dp004
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 06:00:00
#

set -e

SOAP_DIR="@SOAP_DIR@"
RUN_DIR="@RUN_DIR@"
SIM_NAME="@SIM_NAME@"
OUTPUT_DIR="${RUN_DIR}/SOAP-HBT"
PARAMETER_FILE="${OUTPUT_DIR}/parameters.yml"

# Maximum number of jobs to run at once
MAX_JOBS=4

# Check whether output $1 can be processed, printing why not if it can't
check_output() {
  if ! awk '{print $1}' "${RUN_DIR}/HBT-HERONS/timing.log" | grep -qx "$1"; then
    echo "Skipping output $1: HBT-HERONS has not completed it"
    return 1
  fi
  # The virtual snapshot is the last file set to read-only, so if it exists and
  # is read-only then all the steps for this output have completed
  local virtual="${OUTPUT_DIR}/colibre_with_SOAP_membership_$(printf '%04d' "$1").hdf5"
  if [ -e "${virtual}" ] && [ ! -w "${virtual}" ]; then
    echo "Skipping output $1: SOAP has already completed it"
    return 1
  fi
}

# ---------------------------------------------------------------------------
# Run directly: submit the outputs to process as a job array
# ---------------------------------------------------------------------------
if [ -z "${SLURM_JOB_ID}" ]; then
  if [ $# -eq 0 ]; then
    # All the outputs labelled "Snapshot" (removing any Windows line endings)
    outputs=$(tr -d '\r' < "${RUN_DIR}/output_list.txt" | grep -v '^#' | grep -v '^ *$' \
      | awk -F, '{gsub(/ /, "", $2); if ($2 == "Snapshot") print NR - 1}')
  elif [ $# -eq 1 ]; then
    outputs=""
    for part in ${1//,/ }; do
      if [[ $part =~ ^([0-9]+)-([0-9]+)$ ]]; then
        outputs+=" $(seq $((10#${BASH_REMATCH[1]})) $((10#${BASH_REMATCH[2]})))"
      elif [[ $part =~ ^[0-9]+$ ]]; then
        outputs+=" $((10#$part))"
      else
        echo "Invalid output '${part}'. Give a list such as 127, 92,127 or 90-100."
        exit 1
      fi
    done
  else
    echo "Usage: ./run_soap.sh [outputs]"
    exit 1
  fi

  to_run=()
  for output in $(echo ${outputs} | tr ' ' '\n' | sort -n -u); do
    if check_output "${output}"; then
      to_run+=("${output}")
    fi
  done
  if [ ${#to_run[@]} -eq 0 ]; then
    echo "No outputs to process"
    exit 0
  fi

  echo "Submitting outputs: ${to_run[*]}"
  sbatch --array="$(IFS=,; echo "${to_run[*]}")%${MAX_JOBS}" "$(realpath "$0")"
  exit 0
fi

# ---------------------------------------------------------------------------
# Run by slurm: process one output
# ---------------------------------------------------------------------------
if [ -z "${SLURM_ARRAY_TASK_ID}" ]; then
  echo "Run ./run_soap.sh directly (not with sbatch) to submit the jobs"
  exit 1
fi
check_output "${SLURM_ARRAY_TASK_ID}"
snapnum=$(printf '%04d' "${SLURM_ARRAY_TASK_ID}")

module purge
module load python/3.12.4 gnu_comp/14.1.0 openmpi/5.0.3 parallel_hdf5/1.12.3
source "${SOAP_DIR}/openmpi-5.0.3-hdf5-1.12.3-env/bin/activate"

# Stripe the membership files across all the lustre OSTs
membership_dir="${OUTPUT_DIR}/membership_${snapnum}"
mkdir -p "${membership_dir}"
lfs setstripe --stripe-count=-1 --stripe-size=32M "${membership_dir}"

cd "${SOAP_DIR}"
mpirun -- python3 -u -m mpi4py SOAP/run_soap.py \
  "${PARAMETER_FILE}" \
  --sim-name="${SIM_NAME}" --snap-nr="${SLURM_ARRAY_TASK_ID}" --chunks=1 --skip-named-columns

echo "Setting files to read-only"
chmod a=r "${OUTPUT_DIR}/halo_properties_${snapnum}.hdf5"
chmod a=r "${membership_dir}"/membership_${snapnum}.*.hdf5
chmod a=r "${OUTPUT_DIR}/colibre_with_SOAP_membership_${snapnum}.hdf5"

echo "Job complete!"
