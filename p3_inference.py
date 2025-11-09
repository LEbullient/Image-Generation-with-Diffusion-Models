import os
import json
import random
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import time

from cldm.model import create_model, load_state_dict
from ldm.models.diffusion.ddim import DDIMSampler
import cv2


def load_image(path, rgb=True, normalize=True):
    """Load and preprocess image for ControlNet."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Cannot open image: {path}")
    if rgb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0 if normalize else image
    return image


def tensor_to_pil(tensor):
    """Convert output tensor ([-1,1]) to uint8 PIL image."""
    image = (tensor.clamp(-1, 1) + 1.0) / 2.0  # -> [0,1]
    image = (image * 255).cpu().numpy().astype(np.uint8)
    image = np.transpose(image, (1, 2, 0))
    return Image.fromarray(image)

def fix_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def run_inference(model, sampler, control_image, prompt, num_steps=20, seed=42, ddim_eta=0.0):
    """Run inference for one sample."""
    fix_seed(seed)
    control = torch.from_numpy(control_image.copy()).float().permute(2, 0, 1).unsqueeze(0)
    control = control.to(model.device)

    cond = {
        "c_concat": [control],
        "c_crossattn": [model.get_learned_conditioning([prompt])]
    }
    un_cond = {
        "c_concat": [control],
        "c_crossattn": [model.get_learned_conditioning([""])]
    }

    shape = (4, control.shape[2] // 8, control.shape[3] // 8)
    samples, _ = sampler.sample(
        S=num_steps,
        conditioning=cond,
        batch_size=1,
        shape=shape,
        verbose=False,
        unconditional_guidance_scale=9.0,
        unconditional_conditioning=un_cond,
        eta=ddim_eta
    )
    x_samples = model.decode_first_stage(samples)
    return tensor_to_pil(x_samples[0])


def main():
    parser = argparse.ArgumentParser(description="Inference for fill50k ControlNet model")
    parser.add_argument("--ckpt", type=str, default="./p3.ckpt", help="Path to model checkpoint")
    parser.add_argument("--yaml", type=str, default="./cldm_v15.yaml", help="Path to model config")
    parser.add_argument("--json_path", type=str, default="../hw2_data/fill50k/testing/prompt.json", help="Path to prompt.json")
    parser.add_argument("--source_dir", type=str, default="../hw2_data/fill50k/testing/source", help="Path to test source images")
    parser.add_argument("--output_dir", type=str, default="../p3_output")
    parser.add_argument("--steps", type=int, default=50, help="Number of DDIM sampling steps") # steps=100: 386 seconds inference time, steps=150: 580 seconds inference time. Start from 10:53
    parser.add_argument("--seed", type=int, default=1024, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda", help="Device: cuda or cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading model from {args.ckpt}")
    model = create_model(args.yaml).to(device)
    model.load_state_dict(load_state_dict(args.ckpt, location=device))
    model.eval()
    sampler = DDIMSampler(model)

    os.makedirs(args.output_dir, exist_ok=True)

    # Read test json
    with open(args.json_path, "r") as f:
        data = [json.loads(line) for line in f]

    print(f"Loaded {len(data)} samples for inference.")
    for item in tqdm(data, desc="Generating"):
        src_name = item["source"]
        tgt_name = item["target"]
        prompt = item.get("prompt", "")

        src_path = os.path.join(args.source_dir, os.path.basename(src_name))
        out_path = os.path.join(args.output_dir, os.path.basename(tgt_name))

        if not os.path.exists(src_path):
            print(f"Warning: source not found {src_path}")
            continue

        control_img = load_image(src_path)
        result = run_inference(model, sampler, control_img, prompt, num_steps=args.steps, seed=args.seed)
        result.save(out_path)

    print(f"Inference complete. Results saved in {args.output_dir}")


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    print(f"Total inference time: {end_time - start_time:.2f} seconds")
