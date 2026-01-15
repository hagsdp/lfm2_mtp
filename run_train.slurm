#!/bin/bash
#SBATCH --job-name=lfm2_medusa
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err


export MLFLOW_TRACKING_URI="file:$PWD/mlruns"
export MLFLOW_EXPERIMENT_NAME="lfm2-medusa"
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Run training
srun python3 scripts/train_medusa_lfm2_heads.py   --model_name_or_path ./models/LFM2-2.6B   --data_path ultrachat_5k.json   --output_dir ./checkpoints/lfm2_medusa_heads   --per_device_train_batch_size 1   --gradient_accumulation_steps 16   --learning_rate 2e-4   --num_train_epochs 1   --logging_steps 10   --save_steps 500   --model_max_length 2048   --medusa_num_heads 2   --medusa_num_layers 1   --report_to none