#!/bin/bash
# Distributed sliding-window eval on TEST set for ckpt_ep4_step800.
# Uses 4 GPUs (CUDA_VISIBLE_DEVICES=3,4,5,6).
# Output: scratch/region_contrast_output/test_eval_results/ckpt_ep4_step800.json

set -e

cd /home/zfs01/liups/ProtST-main

CUDA_VISIBLE_DEVICES=3,4,5,6 \
    conda run -n lps-protst --no-capture-output \
    torchrun --nproc_per_node=4 --master_port=29877 \
    script/eval_test_sliding_window.py \
        --config config/region_contrast/region_contrast_esm2.yaml \
        --ckpt_dir scratch/region_contrast_output \
        --ckpt_glob 'ckpt_ep4_step800.pth' \
        --test_file /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit/test.jsonl.gz \
        --output_subdir test_eval_results
