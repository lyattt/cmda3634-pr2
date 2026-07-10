#!/bin/bash
#SBATCH -J cifar10_ddp
#SBATCH --time=00:10:00
#SBATCH --account=cmda3634_rjh
#SBATCH --partition=a30_normal_q
#SBATCH --qos=fal_a30_normal_base
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH -o output.log
#SBATCH -e error.%j.err

source ~/cmda3634-pr2/pytorch/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

IFS=',' read -r -a ngpus <<< "$CUDA_VISIBLE_DEVICES"

export MASTER_ADDR=localhost
export MASTER_PORT=29500

srun python cifar10_ddp.py \
  --num-gpus ${#ngpus[@]} \
  --num-nodes 1 \
  --node-id 0 \
  --epochs 50 \
  --batch-size 32 \
  --lr 0.004 





