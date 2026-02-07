#!/bin/bash
#SBATCH --job-name=FaceSwap_G8
#SBATCH --output=training_log.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00

# 1. CLEAN ENVIRONMENT
module purge
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH

# 2. SOURCE CONDA MANUALLY
source /home/apps/miniconda3/bin/activate || source /opt/anaconda3/bin/activate

# 3. ACTIVATE THE WORKING ENVIRONMENT
# (Already created in your previous run, so this will be fast)
source activate ./working_env

# 4. INSTALL MISSING DEPENDENCIES
echo "--- Installing Tensorboard and Missing Deps ---"
pip install --no-cache-dir tensorboard insightface

# 5. MOVE TO PROJECT
cd /home/dai01/group8/to_test

# 6. SYSTEM CHECK
echo "--- FINAL SYSTEM CHECK ---"
python -c "import _ctypes; import tensorboard; print('SUCCESS: Environment is fully ready!')"

# 7. START TRAINING
echo "--- STARTING TRAINING ---"
python -u train.py \
    --dataset "datasets/VGGFace2-HQ" \
    --name "run1" \
    --num_sources 5 \
    --batchSize 4 \
    --total_steps 5000 \
    --lambda_L1 1.0 \
    --lambda_id 10.0
