#!/usr/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=0-20
#SBATCH --constraint=h100
#SBATCH -J CE_fullcosmo_2evo
#SBATCH --exclude=workergpu067

module load cuda/12 cudnn

source /mnt/home/amoran/GW_pop_cosmo_inference/.venv/bin/activate
unset LD_LIBRARY_PATH

cd /mnt/home/amoran/GW_pop_cosmo_inference/scripts/

srun python run_inf.py --config /mnt/home/amoran/GW_pop_cosmo_inference/scripts/run_configs/CE_ne_fullcosmo_2evo.ini
