from typing import Dict, Tuple
from tqdm import tqdm
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
import torchvision.transforms as trns
from torchvision.datasets import MNIST
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os
from PIL import Image
import csv
from p1_model import *

def train():
    n_epoch = 100
    batch_size = 512
    n_T = 500  # 500
    device = "cuda:5" if torch.cuda.is_available() else "cpu"
    n_classes = 10
    n_feat = 256  # 128 ok, 256 better (but slower)
    lrate = 2e-4
    save_model = True
    save_dir = "ckpt/p1_mnistm/"
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir, exist_ok=True)


    ws_test = [0.0, 0.5, 2.0]  # weights of generative guidance

    ddpm = DDPM(
        nn_model=ContextUnet(in_channels=3, n_feat=n_feat, n_classes=n_classes),
        betas=(1e-4, 0.02),
        n_T=n_T,
        device=device,
        drop_prob=0.2,
    )
    ddpm.to(device)

    tf = transforms.Compose(
        [transforms.ToTensor()]
    )  # mnist is already normalised 0 to 1

    train_dir = "hw2_data/digits/mnistm/data"
    train_dir_csv = "hw2_data/digits/mnistm/train.csv"
    # train_dir = "hw2_data/digits/svhn/data"
    # train_dir_csv = "hw2_data/digits/svhn/train.csv"

    dataset = ImageDataset(
        file_path=train_dir,
        csv_path=train_dir_csv,
        transform=tf,
    )

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=5)
    optim = torch.optim.Adam(ddpm.parameters(), lr=lrate)

    for ep in range(n_epoch):
        print(f"epoch {ep}")
        ddpm.train()

        # linear lrate decay
        optim.param_groups[0]["lr"] = lrate * (1 - ep / n_epoch)

        pbar = tqdm(dataloader)
        loss_ema = None
        for x, c in pbar:
            optim.zero_grad()
            x = x.to(device)
            c = c.to(device)
            loss = ddpm(x, c)
            loss.backward()
            if loss_ema is None:
                loss_ema = loss.item()
            else:
                loss_ema = 0.95 * loss_ema + 0.05 * loss.item()
            pbar.set_description(f"loss: {loss_ema:.4f}")
            optim.step()


        ddpm.eval()
        with torch.no_grad():
            n_sample = 4 * n_classes
            for w_i, w in enumerate(ws_test):
                x_gen, x_gen_store = ddpm.sample(
                    n_sample, (3, 28, 28), device, 'mnistm', guide_w=w
                )
                # append some real images at bottom, order by class also
                x_real = torch.Tensor(x_gen.shape).to(device)
                for k in range(n_classes):
                    for j in range(int(n_sample / n_classes)):
                        try:
                            idx = torch.squeeze((c == k).nonzero())[j]
                        except:
                            idx = 0
                        x_real[k + (j * n_classes)] = x[idx]

                x_all = torch.cat([x_gen, x_real])
                grid = make_grid(x_all * -1 + 1, nrow=10)
                save_image(grid, save_dir + f"image_ep{ep}_w{w}.png")
                print("saved image at " + save_dir + f"image_ep{ep}_w{w}.png")

        # optionally save model
        if save_model and ep == int(n_epoch - 1) or ep % 10 == 0:
            torch.save(ddpm.state_dict(), save_dir + f"model_{ep}.pth")


if __name__ == "__main__":
    train()
    