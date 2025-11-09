import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as trns
from torchvision.utils import save_image, make_grid
import os
from PIL import Image
import random
import csv
import argparse
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from p1_model import DDPM, ContextUnet
from torch.cuda.amp import autocast


def fix_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def inference(save_dir, mnist_model_path, svhn_model_path):
    n_T = 500
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    n_classes = 10

    ddpm = DDPM(
        nn_model=ContextUnet(in_channels=3, n_feat=256, n_classes=10),
        betas=(1e-4, 0.02),
        n_T=500,
        device=device,
        drop_prob=0.0,
    )

    """
    MNIST-M for even digits
    """
    ddpm.load_state_dict(torch.load(mnist_model_path, map_location=device))
    ddpm.to(device)
    mnistm_images_path = os.path.join(save_dir, 'mnistm')
    os.makedirs(mnistm_images_path, exist_ok=True)

    ddpm.eval()
    with torch.no_grad():
        n_sample = 50 * (n_classes // 2)

        with torch.autocast(device_type=device):
            x_gen, x_store = ddpm.sample(n_sample, (3, 28, 28), device, 'mnistm', guide_w=2)

        even_labels = [0, 2, 4, 6, 8]
        for i in range(n_sample):
            label = even_labels[i % len(even_labels)]
            sample_idx = i // len(even_labels) + 1
            save_image(x_gen[i], os.path.join(mnistm_images_path, f"{label}_{sample_idx:03d}.png"))
            
            # # for problem 1-3
            # if i == 0:
            #     for j, x_t in enumerate(x_store):
            #         save_image(x_t, os.path.join("p1-3", f"{label}_{sample_idx:03d}_{j}.png"))

    """
    SVHN dataset for odd digits
    """
    ddpm.load_state_dict(torch.load(svhn_model_path, map_location=device))
    ddpm.to(device)
    svhn_images_path = os.path.join(save_dir, 'svhn')
    os.makedirs(svhn_images_path, exist_ok=True)

    ddpm.eval()
    with torch.no_grad():
        n_sample = 50 * (n_classes // 2)

        with torch.autocast(device_type=device):
            x_gen, x_store = ddpm.sample(n_sample, (3, 28, 28), device, 'svhn', guide_w=2)
        
        odd_labels = [1, 3, 5, 7, 9]
        for i in range(n_sample):
            label = odd_labels[i % len(odd_labels)]
            sample_idx = i // len(odd_labels) + 1
            save_image(x_gen[i], os.path.join(svhn_images_path, f"{label}_{sample_idx:03d}.png"))
            
            # # for problem 1-3
            # if i == 0:
            #     for j, x_t in enumerate(x_store):
            #         save_image(x_t, os.path.join("p1-3", f"{label}_{sample_idx:03d}_{j}.png"))

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_image_dir', type=pathlib.Path, default='./p1_output')
    parser.add_argument("--mnist_model_path", type=pathlib.Path, default='./ckpt/p1_mnistm/model_99.pth')
    parser.add_argument("--svhn_model_path", type=pathlib.Path, default='./ckpt/p1_svhn/model_99.pth')
    args = parser.parse_args()
    
    os.makedirs(args.output_image_dir, exist_ok=True)
    fix_seed(42)
    inference(save_dir=args.output_image_dir, mnist_model_path=args.mnist_model_path, svhn_model_path=args.svhn_model_path)