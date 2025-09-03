import random
import torch

import argparse
import os
import shutil

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils

import time

import glob


def train_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", "-y", type=str,
                        required=True,
                        # default="",
                        help="data generation yaml file needed ")
    parser.add_argument("--model_dir",
                        default="",
                        help="Continued training path")
    parser.add_argument("--load_pretrained", type=str,
                        default="")
    parser.add_argument("--fusion_method", "-f", default="intermediate", help="passed to inference.")
    parser.add_argument('--ddp', action='store_true', default=False,
                        help='enable distributed data parallel (DDP) mode')
    parser.add_argument('--gpu', type=str, default="0",
                        help='gpu id to use, e.g., "0,1" for two GPUs')
    opt = parser.parse_args()
    return opt


def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)

    if opt.model_dir:
        model_dir = opt.model_dir
    elif opt.model_dir == "" and opt.hypes_yaml:
        model_dir = train_utils.setup_train(hypes)
        config_path = os.path.join(model_dir, 'config.yaml')
        if os.path.isfile(config_path):
            os.remove(config_path)
        shutil.copy(opt.hypes_yaml, config_path)
    else:
        raise ValueError("Please provide a model directory or a hypes_yaml file for training.")

    train_suffix = ""
    if "coplot" in hypes['model']['core_method']:
        train_suffix = "_pt"

    if hypes['model']['args'].get('w_noise', None):
        train_suffix += "_w_noise"

    if opt.ddp:
        # if opt.gpu == "0":
        #     opt.gpu = "0,1"
        gpu_num = len(opt.gpu.split(","))
        train_cmd = f"CUDA_VISIBLE_DEVICES={opt.gpu} torchrun --nproc_per_node={gpu_num} --standalone opencood/tools/train_ddp{train_suffix}.py --hypes_yaml None --model_dir {model_dir} --fusion_method {opt.fusion_method}"
    else:
        train_cmd = f"CUDA_VISIBLE_DEVICES={opt.gpu} python opencood/tools/train{train_suffix}.py --hypes_yaml None --model_dir {model_dir}  --fusion_method {opt.fusion_method}"

    if opt.load_pretrained:
        train_cmd += f"  --load_pretrained {opt.load_pretrained}"

    test_cmd = f"CUDA_VISIBLE_DEVICES={opt.gpu} python opencood/tools/inference.py --model_dir {model_dir}  --save_vis_interval 200  --fusion_method {opt.fusion_method}"

    print(train_cmd)
    time_train_start = time.time()
    train_status = os.system(train_cmd)
    time_train_end = time.time()

    # ddp training may leave multiple bestval
    bestval_model_list = glob.glob(os.path.join(model_dir, "net_epoch_bestval_at*"))

    if len(bestval_model_list) > 1:
        import numpy as np
        bestval_model_epoch_list = [eval(x.split("/")[-1].lstrip("net_epoch_bestval_at").rstrip(".pth")) for x in
                                    bestval_model_list]
        ascending_idx = np.argsort(bestval_model_epoch_list)
        for idx in ascending_idx:
            if idx != (len(bestval_model_list) - 1):
                os.remove(bestval_model_list[idx])

    bestval_model_list = glob.glob(os.path.join(model_dir, "net_epoch_bestval_at*"))



    print(test_cmd)
    time_test_start = time.time()
    if len(bestval_model_list) == 1:
        os.system(test_cmd)
    time_test_end = time.time()

    print("train time:")
    print(time_train_end - time_train_start)
    print("test time:")
    print(time_test_end - time_test_start)


if __name__ == "__main__":
    main()