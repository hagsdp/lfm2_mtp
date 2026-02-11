#!/bin/bash
#SBATCH --job-name=lfm2_medusa
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --dependency=afterany:3327



export MLFLOW_TRACKING_URI="file:$PWD/mlruns"
export MLFLOW_EXPERIMENT_NAME="lfm2-medusa"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun python3 scripts/train_medusa_lfm2_heads.py \
  --model_name_or_path ./models/LFM2-2.6B \
  --output_dir ./checkpoints/lfm2_medusa_heads/${SLURM_JOB_ID} \
  --medusa_loss_decay 0.8 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 3e-4 \
  --num_train_epochs 2 \
  --logging_steps 20 \
  --save_steps 500 \
  --model_max_length 2048 \
  --medusa_num_heads 3 \
  --medusa_num_layers 10 \
  --medusa_mlp_ratio 10 \
  --posterior_threshold 0.09 \
  --posterior_alpha 0.3 \
  --medusa_choices_preset 3heads \
  --enable_mlflow \
  --mlflow_experiment lfm2-medusa \
  --mlflow_run_name "medusa_${SLURM_JOB_ID}"