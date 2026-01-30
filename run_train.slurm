#!/bin/bash
#SBATCH --job-name=lfm2_medusa
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=20:00:00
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
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-3 \
  --num_train_epochs 1 \
  --logging_steps 10 \
  --save_steps 500 \
  --model_max_length 2048 \
  --medusa_num_heads 3 \
  --medusa_num_layers 6 \
  --medusa_mlp_ratio 3 \
  --posterior_threshold 0.09 \
  --posterior_alpha 0.3 \
  --medusa_choices_preset 3heads \
  --report_to mlflow \
  --run_name "medusa_${SLURM_JOB_ID}"
