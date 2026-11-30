#!/bin/bash -l

#SBATCH --cpus-per-task=1
#SBATCH -o ./logs/descendant_info/%x.out
#SBATCH -p cosma8
#SBATCH -A dp004
# Resources needed (cosma8, 1 TB/node), depends on particle number:
#   N0752 and below: 1 node,  <30 min
#   N1504:           1 node,  ~1.5 hours
#   N3008:           2 nodes, 10 hours
#SBATCH --nodes=1
#SBATCH -t 03:00:00

set -e

module purge
module load python/3.12.4 gnu_comp/14.1.0 openmpi/5.0.3 parallel_hdf5/1.12.3
source openmpi-5.0.3-hdf5-1.12.3-env/bin/activate

# The run to process is passed as the job name, e.g.
# sbatch -J L0100N1504/Thermal scripts/COLIBRE/compute_descendant_info.sh
sim="${SLURM_JOB_NAME}"
input_dir="/cosma8/data/dp004/colibre/Runs"
output_dir="/cosma8/data/dp004/dc-mcgi1/COLIBRE/SOAP-DescendantInfo"
final_snapnum=127

hbt_basename="${input_dir}/${sim}/HBT-HERONS/sorted_catalogues/OrderedSubSnap_{snap_nr:03d}.hdf5"
snapshot_basename="${input_dir}/${sim}/snapshots/colibre_{snap_nr:04d}/colibre_{snap_nr:04d}.{file_nr}.hdf5"
soap_basename="${input_dir}/${sim}/SOAP-HBT/halo_properties_{snap_nr:04d}"
output_basename="${output_dir}/${sim}/SOAP-DescendantInfo/descendant_info_{snap_nr:04d}"

# An output catalogue is written for every snapshot, even if there is no
# SOAP catalogue. Where a SOAP catalogue exists, the script does a cross check.
# Remove --soap-basename to skip the comparison.
mpirun -- python -u misc/compute_descendant_info.py \
  --hbt-basename ${hbt_basename} \
  --snapshot-basename ${snapshot_basename} \
  --soap-basename ${soap_basename} \
  --output-basename ${output_basename} \
  --final-snap-nr ${final_snapnum}

chmod a=r "${output_dir}/${sim}/SOAP-DescendantInfo/"descendant_info_*.hdf5

echo "Job complete!"
