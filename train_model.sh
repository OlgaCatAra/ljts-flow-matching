#!/bin/bash -l
# ======================================================================================================================
# Training command used for the model in the paper
#   "Accelerating Molecular Dynamics Equilibration of Lennard–Jones with Conditional Flow Matching" (PASC27)
# ======================================================================================================================
#SBATCH --job-name=ljts_fm_train
#SBATCH --partition=<gpu_partition>
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/train.out
#SBATCH --error=logs/train.err

# ---- SETTINGS (edit if your files are elsewhere) ---------------------------------------------------------------------
DATA_DIR=${DATA_DIR:-data}                  # folder with train_data.pkl and val_data.pkl (see data/README.md)
STATS_DIR=${STATS_DIR:-checkpoints}         # folder with mean.npy and std.npy
OUT_DIR=${OUT_DIR:-runs/paper_model}        # output folder 
SEED=44

# ---- Environment ------------------------------------------------------------------------------------------------------
# Activate your Python environment here, e.g.:
#   conda activate ljts-fm
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1

mkdir -p logs "$OUT_DIR"

# ---- Diagnostics ------------------------------------------------------------------------------------------------------
echo "=================================================================="
echo "job:      ${SLURM_JOB_ID:-local}"
echo "node:     $(hostname)"
echo "started:  $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || echo "nvidia-smi not available"
python -c "import torch; print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
echo "=================================================================="

# ---- Training ---------------------------------------------------------------------------------------------------------
python train.py \
  --train_path "$DATA_DIR/train_data.pkl" --val_path "$DATA_DIR/val_data.pkl" \
  --mean_file "$STATS_DIR/mean.npy" --std_file "$STATS_DIR/std.npy" \
  --n_train_scenarios 0 --n_val_scenarios 0 --save_used_data 0 \
  --dim 64 --n_mp 3 --knn_k 8 --n_rbf 16 --coupling hungarian --hungarian_block 32 \
  --edge_feat rbf_dist2 --lj_r_floor 0.4 --lj_sigma 1.0 --time_embed linear --subtract_mean_velocity \
  --solver euler --rollout_steps 10 --energy_every 4 \
  --energy_weight 0.03 --energy_match 0 --sk_weight 0.0 --sk_kmax 2.0 --u_weight 0.3 --u_ramp tconf --tconf_huber 0.1 \
  --energy_k 5 --energy_r_floor 0.75 --energy_r_cut 1.0 --energy_warmup_epochs 5 \
  --rdf_weight 0.04 --rdf_k 50 --rdf_r_max 2.5 --rdf_n_bins 40 --rdf_bin_sigma 0.03 --rdf_warmup_epochs 5 \
  --three_body_weight 0.06 --three_body_k 15 --three_body_r_max 1.6 --three_body_n_bins 25 --three_body_n_anchors 20 \
  --three_body_bin_sigma 0.03 --three_body_anchor_sigma 0.03 --three_body_warmup_epochs 15 \
  --force_mean_weight 0.0003 --force_w1_weight 0.0003 --force_k 15 --force_r_cut 2.5 --force_r_floor 0.75 \
  --force_n_q 64 --force_warmup_epochs 15 \
  --smooth_floor 0 \
  --tconf_ratio_weight 0.3 --tconf_target cond --tconf_k 64 --tconf_start_epoch 0 --tconf_warmup_epochs 15 \
  --select_by phys \
  --spike_factor 10.0 --spike_window 100 \
  --max_epochs 500 --lr 1e-3 --grad_clip 1.0 --accum_steps 4 --fm_reps 2 --val_subset 0 --log_every 10 \
  --metric_every 5 --track_n_eval 4 --track_steps 10 --track_solver euler --plot_every 10 \
  --n_eval 10 --metric_steps 10 --eval_solvers euler,rk4 \
  --run_name paper_model --out_dir "$OUT_DIR" --seed $SEED --accelerator gpu
