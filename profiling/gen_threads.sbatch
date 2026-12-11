#!/bin/bash -l
#SBATCH --job-name=gen_threads
#SBATCH --partition=allcpu
#SBATCH --nodes=1
#SBATCH --exclusive --nodelist="max-exfl[361-456,464-469],max-wn[104-121]"
#SBATCH --time=06:00:00
#SBATCH --output=gen_threads-%j.out

#SBATCH --cpus-per-task=64
#SBATCH --hint=nomultithread        # physical cores only, if the node has SMT

echo "first"
echo MKL_NUM_THREADS
echo "second"
echo $MKL_NUM_THREADS

export OMP_NUM_THREADS=$MKL_NUM_THREADS
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# only the python process gets jemalloc
LD_PRELOAD=$CONDA_PREFIX/lib/libjemalloc.so.2 \
MALLOC_CONF="background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1" \



module load maxwell mamba
. mamba-init
mamba activate /data/dust/group/it/dma_hpc_rg/user_scratch/olga/Code/my-env


/usr/bin/time --verbose python gen_threads.py
python plot_gen_threads.py --csv thread_probe3/gen_threads_runs.csv



