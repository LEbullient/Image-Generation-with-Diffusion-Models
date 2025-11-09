import torch
from p2_model import DDIM
from UNet import UNet
from torchvision.utils import save_image
import os
import argparse
import pathlib

def gen_image(noise, model):
    
    channels = 3
    height = 256
    width = 256

    # Use the noise to get deterministic generated images
    generated_image = model.sample(
        batch_size=1,
        channels=channels,
        height=height,
        width=width,
        ground_truth_noise=noise  # Shape: (1, 3, 256, 256)
    )

    return generated_image


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--noise_folder', type=pathlib.Path, required=False, default='./hw2_data/face/noise')
    parser.add_argument("--output_folder", type=pathlib.Path, required=False, default='./p2_output')
    parser.add_argument('--unet_model_path', type=pathlib.Path, required=False, default='./hw2_data/face/UNet.pt')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load the pre-trained UNet model
    unet_model = UNet().to(device)
    state_dict = torch.load(args.unet_model_path, map_location=device)
    unet_model.load_state_dict(state_dict)
    print(f"Loaded pre-trained UNet model from {args.unet_model_path}")
    unet_model.eval()

    DDIM_model = DDIM(
        model=unet_model,
        n_timesteps=1000,
        n_steps=50, # 981, 961, 941, ...
        eta=0,  # Set to 0 for deterministic sampling
        device=device
    )


    os.makedirs(args.output_folder, exist_ok=True)
    for i in range(10):
        # load ground truth noise for deterministic sampling
        noise_path = os.path.join(args.noise_folder, f"{i:02d}.pt")
        noise = torch.load(noise_path).to(device)
    
        output_image = gen_image(noise=noise, model=DDIM_model)

        # Save the generated image
        output_image_path = os.path.join(args.output_folder, f"{i:02d}.png")

        # Min-Max Normalization
        min_val = torch.min(output_image)
        max_val = torch.max(output_image)
        norm_output_image = (output_image - min_val) / (max_val - min_val)

        save_image(norm_output_image, output_image_path)