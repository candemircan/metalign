#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --nice=10000
#SBATCH --time=24:00:00
#SBATCH --output=logs/laion_rsa_%x_%j.out

# arg1: stimulus mode (max|shared). Betas stage to node-local scratch and are deleted per session;
# the laion data-dir config is isolated per job so concurrent jobs don't clobber each other.
STIM=${1:-max}
SETUPS=${2:-base,tefull,main,dinosae,pca,whiten,randproj,probe,nearestconcept}   # saedirect is left out by default (it loads vit_prisma)
EXTRA=${3:-}                                                                         # extra eval flags, e.g. --centre
JOBDD=/localscratch/$SLURM_JOB_ID/laion
mkdir -p "$JOBDD/data" "$JOBDD/config"
export XDG_CONFIG_HOME="$JOBDD/config"
uv run python -c "from laion_fmri.config import dataset_initialize; dataset_initialize('$JOBDD/data')"
printf 'I AGREE\n' | uv run python -c "from laion_fmri.download import accept_license; accept_license()"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one ROI per worker process
uv run bin/eval_brain_rsa_laion.py --stimuli "$STIM" --setups "$SETUPS" $EXTRA
