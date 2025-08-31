#!/bin/sh

#---------------------------------------HSCMnet--------------------------------------#
# train Unet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model Unet --batch_size 8 --output_dir logs/Unet --device cuda

# train HSCMnet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model HSCMnet --batch_size 8 --output_dir logs/HSCMnet --device cuda

# test Unet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model Unet --eval --dataset MYOPS2020 --sequence test_3modalities --resume logs/Unet/checkpoint.pth --output_dir results --device cuda

# test HSCMnet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model HSCMnet --eval --dataset MYOPS2020 --sequence test_3modalities --resume logs/HSCMnet/checkpoint.pth --output_dir results --device cuda
