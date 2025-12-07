import torch
from diffusers import StableDiffusionPipeline, AutoencoderKL
from diffusers.loaders import AttnProcsLayers
from PIL import Image
import os
import argparse
import imageio

def save_video(frames, output_path, fps=8):
    # frames is a list of PIL images
    frames_np = [ (frame).convert("RGB") for frame in frames ]
    frames_np = [ ( (torch.tensor(list(f.getdata())).reshape(f.size[1], f.size[0], 3).numpy()).astype("uint8") ) for f in frames_np ]
    imageio.mimsave(output_path, frames_np, fps=fps)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=str, default="output_video")
    args = parser.parse_args()

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("Loading base model…")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch_dtype,
        safety_checker=None
    ).to("cuda")

    print("Loading LoRA weights…")
    lora_attn_procs = AttnProcsLayers.load(args.lora_path)
    pipe.unet.set_attn_processor(lora_attn_procs)

    os.makedirs(args.output, exist_ok=True)

    print("Generating frames…")

    frames = []
    prompt = args.prompt

    # Generate frames individually (safe for 6GB VRAM)
    for i in range(args.frames):
        print(f"Generating frame {i+1}/{args.frames}")
        image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
        frame_path = os.path.join(args.output, f"frame_{i:04d}.png")
        image.save(frame_path)
        frames.append(image)

    print("Saving MP4 video…")
    save_video(frames, os.path.join(args.output, "video.mp4"), fps=8)

    print(f"Done! Video saved at: {args.output}/video.mp4")


if __name__ == "__main__":
    main()
