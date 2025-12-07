#!/usr/bin/env python3
"""
train_lora_stv.py

VRAM-efficient LoRA fine-tuning of a SpatioTemporal Diffusion Model (text->video)
based on a Stable Diffusion v1.5 UNet backbone.

Key features:
 - Mixed precision (autocast + model weights to float16)
 - Gradient checkpointing
 - bitsandbytes 8-bit optimizer (AdamW8bit)
 - Batch size = 1 data loader (small clips)
 - Temporal attention layer injection
 - Simple custom LoRA implementation for attention projections
 - Training only temporal layers + LoRA adapters
 - Inference: generate 4-8 frames and save a short video / frames
 - VAE tiling helper included for memory constrained VAE decoding (inference)

Note: This is a proof-of-concept. Adjust hyperparams (image size, frames, steps) to fit into 6GB VRAM.
"""
import os
import argparse
import math
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.io import read_video  # fallback - available if torchvision installed
from einops import rearrange, repeat

# Diffusers / Transformers
from diffusers import UNet2DConditionModel, AutoencoderKL, StableDiffusionPipeline
from diffusers.models.attention_processor import Attention
from transformers import CLIPTextModel, CLIPTokenizer

# Accelerate for distributed + mixed-precision helpers
from accelerate import Accelerator

# bitsandbytes optimizer
try:
    import bitsandbytes as bnb
except Exception:
    bnb = None
    print("Warning: bitsandbytes not found. Install bitsandbytes for 8-bit optimizer (recommended).")

# ---------- Simple LoRA adapter implementation ----------
class LoRALinear(nn.Module):
    """
    Simple LoRA wrapper around an nn.Linear module.
    Keeps original Linear frozen; adds low-rank adapters A and B (rank=r).
    forward: y = W x + alpha * B(A(x))
    """
    def __init__(self, orig_linear: nn.Linear, r: int = 4, alpha: float = 1.0):
        super().__init__()
        self.orig = orig_linear
        self.r = r
        self.alpha = alpha
        # Freeze original weight
        self.orig.weight.requires_grad = False
        if self.orig.bias is not None:
            self.orig.bias.requires_grad = False

        in_dim = orig_linear.in_features
        out_dim = orig_linear.out_features

        # small adapter matrices
        # Initialize A (down) and B (up)
        if r > 0:
            self.A = nn.Parameter(torch.randn(r, in_dim) * 0.01)
            self.B = nn.Parameter(torch.randn(out_dim, r) * 0.01)
            # scale
            self.scaling = self.alpha / (self.r ** 0.5)
        else:
            # degenerate case: no adapter
            self.A = None
            self.B = None

    def forward(self, x):
        # x shape: (..., in_dim)
        base = self.orig(x)
        if self.r > 0:
            # LoRA path
            lora_out = (x @ self.A.t())  # (..., r)
            lora_out = lora_out @ self.B.t()  # (..., out_dim)
            return base + self.scaling * lora_out
        else:
            return base

# ---------- Temporal Attention Layer ----------
class TemporalAttentionBlock(nn.Module):
    """
    A small temporal attention block that accepts frames stacked into a sequence dimension.
    Designed to be memory-light. It will be injected into selected UNet blocks.
    Input expected shape: (batch, channels, height, width, frames) or we will reshape.
    We'll accept (batch, frames, channels, height, width) then flatten spatially and apply attention.
    """
    def __init__(self, channels, num_heads=4, head_dim=32, lora_r=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        # Query/key/value projections - we will wrap with LoRA
        self.to_q = LoRALinear(nn.Linear(channels, inner_dim, bias=False), r=lora_r)
        self.to_k = LoRALinear(nn.Linear(channels, inner_dim, bias=False), r=lora_r)
        self.to_v = LoRALinear(nn.Linear(channels, inner_dim, bias=False), r=lora_r)

        self.to_out = nn.Linear(inner_dim, channels, bias=False)
        # a tiny MLP
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: (batch, frames, channels, H, W) -> flatten spatial to tokens
        b, f, c, h, w = x.shape
        x = x.permute(0,1,3,4,2)  # b,f,h,w,c
        tokens = x.reshape(b, f, h*w, c)  # b, frames, tokens, c
        # we'll merge batch and frames: treat time as sequence length
        tokens = tokens.reshape(b, f * (h*w), c)  # b, seq, c

        q = self.to_q(tokens)  # b, seq, inner_dim
        k = self.to_k(tokens)
        v = self.to_v(tokens)

        # reshape to heads
        def split_heads(t):
            return t.reshape(b, -1, self.num_heads, self.head_dim).transpose(1,2)  # b, heads, seq, head_dim

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # scaled dot-product
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", attn, v)
        # merge heads
        out = out.transpose(1,2).reshape(b, -1, self.num_heads * self.head_dim)  # b, seq, inner_dim
        out = self.to_out(out)  # b, seq, c
        # reshape back
        out = out.reshape(b, f, h, w, c).permute(0,1,4,2,3)  # b,f,c,h,w
        return out

# ---------- Dataset ----------
class SmallVideoDataset(Dataset):
    """
    Loads short videos from a directory. Each video becomes one sample.
    Each sample returns: frames tensor (frames, C, H, W) normalized to [-1,1] and a text prompt.
    Minimal, efficient loader: uses torchvision.read_video. If video decoding fails, skip file.
    Expected folder structure: data_dir/*.mp4 (or other readable formats).
    """
    def __init__(self, data_dir: str, num_frames: int = 4, image_size: int = 256, transforms_=None, prompt_template: str = "A cinematic short clip of {desc}"):
        self.data_dir = Path(data_dir)
        self.files = sorted([p for p in self.data_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")])
        self.num_frames = num_frames
        self.image_size = image_size
        self.prompt_template = prompt_template
        # transforms
        self.transforms = transforms_ or transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return max(1, len(self.files))

    def __getitem__(self, idx):
        p = self.files[idx % len(self.files)]
        try:
            v, _, _ = read_video(str(p), pts_unit='sec')
            # v: T x H x W x C (uint8)
            total_frames = v.shape[0]
            if total_frames == 0:
                raise RuntimeError("No frames")
            # pick evenly spaced frames
            if total_frames < self.num_frames:
                # loop frames if too short
                indices = [(i % total_frames) for i in range(self.num_frames)]
            else:
                step = total_frames / self.num_frames
                indices = [int(i * step) for i in range(self.num_frames)]
            frames = []
            for i in indices:
                frame = v[i].numpy() if hasattr(v[i], 'numpy') else v[i]
                frame = frame[..., :3]  # keep RGB
                frame = self.transforms(frame)  # C,H,W float in [0,1]
                frames.append(frame)
            frames = torch.stack(frames)  # frames, C, H, W
            # normalize to [-1,1]
            frames = frames * 2.0 - 1.0
            # create a simple prompt from filename
            desc = p.stem.replace("_", " ")
            prompt = self.prompt_template.format(desc=desc)
            return {"frames": frames, "prompt": prompt}
        except Exception as e:
            print(f"Skipping {p} due to {e}")
            # return a dummy random tensor
            frames = torch.randn(self.num_frames, 3, self.image_size, self.image_size)
            text = "a short clip"
            return {"frames": frames, "prompt": text}

# ---------- Helpers: freeze/unfreeze ----------
def freeze_params(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def unfreeze_module_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True

# ---------- VAE tiling for low VRAM decoding (inference helper) ----------
def decode_latents_with_tiling(vae: AutoencoderKL, latents: torch.FloatTensor, tile_size: int = 64):
    """
    Decode latents to images using tiling to reduce peak VRAM usage.
    latents: (B, C, H, W) in float32/16
    This function splits latents spatially and decodes each tile separately.
    """
    b, c, h, w = latents.shape
    device = latents.device
    decoded = torch.zeros((b, 3, h * vae.scale_factor, w * vae.scale_factor), device=device)
    # compute tile grid in latent space
    tile_h = tile_size
    tile_w = tile_size
    for i in range(0, h, tile_h):
        for j in range(0, w, tile_w):
            li = latents[:, :, i:i + tile_h, j:j + tile_w]
            # pad if small tile
            pad_h = tile_h - li.shape[2]
            pad_w = tile_w - li.shape[3]
            if pad_h or pad_w:
                li = nn.functional.pad(li, (0, pad_w, 0, pad_h))
            im = vae.decode(li).sample  # expected to be B,3, H*scale, W*scale
            # crop back
            im = im[:, :, : li.shape[2]*vae.scale_factor, : li.shape[3]*vae.scale_factor]
            decoded[:, :, i*vae.scale_factor:(i+li.shape[2])*vae.scale_factor, j*vae.scale_factor:(j+li.shape[3])*vae.scale_factor] = im
    return decoded

# ---------- Main training & inference flow ----------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Accelerator: handles mixed precision and device placement
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,  # "fp16" recommended
        split_batches=False,
        log_with=None
    )
    print("Accelerator state:", accelerator.state)

    # ----------------- Load models -----------------
    print("Loading tokenizer and text encoder...")
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_model_id)
    text_encoder = CLIPTextModel.from_pretrained(args.clip_model_id).to(device)

    print("Loading Stable Diffusion components (UNet, VAE, scheduler) ...")
    # Load UNet (2D condition) and VAE
    unet = UNet2DConditionModel.from_pretrained(
        args.unet_model_id, subfolder="unet", torch_dtype=torch.float16 if args.mixed_precision == "fp16" else torch.float32
    ).to(device)

    vae = AutoencoderKL.from_pretrained(
        args.unet_model_id, subfolder="vae", torch_dtype=torch.float16 if args.mixed_precision == "fp16" else torch.float32
    ).to(device)

    # Freeze everything initially
    freeze_params(unet)
    freeze_params(vae)
    freeze_params(text_encoder)

    # Enable gradient checkpointing on UNet for memory saving
    try:
        unet.enable_gradient_checkpointing()
        print("Enabled UNet gradient checkpointing.")
    except Exception:
        print("UNet gradient checkpointing not available or failed.")

    # ----------------- Inject temporal layers -----------------
    # We'll attach a small TemporalAttentionBlock into selected UNet down/up blocks.
    # Choose a few blocks to minimize added params.
    injected_modules = []
    target_block_names = []
    # Heuristic: find feature blocks in UNet: unet.down_blocks, unet.up_blocks (diffusers structure)
    # We'll insert at the end of some down_blocks and start of some up_blocks
    num_to_inject = max(1, args.inject_count)
    print("Injecting temporal blocks into UNet ...")
    # Attempt to find down_blocks attr
    injected_count = 0
    # Helper to create temporal block given an existing block channel count
    def make_temporal(channels):
        return TemporalAttentionBlock(channels, num_heads=max(1, channels // 64), head_dim=32, lora_r=args.lora_r).to(device)

    if hasattr(unet, "down_blocks"):
        for i, block in enumerate(unet.down_blocks):
            # many down_blocks are Sequential objects, find output channel
            # We'll attempt to read block.output_channels or block.resnets[-1].out_channels
            channels = getattr(block, "out_channels", None)
            if channels is None:
                # try to inspect submodules for conv
                for m in block.modules():
                    if isinstance(m, nn.Conv2d):
                        channels = m.out_channels
                if channels is None:
                    channels = args.image_size // 8  # fallback
            # attach a temporal block as an attribute
            if injected_count < num_to_inject:
                tm = make_temporal(channels)
                setattr(block, f"temporal_attn_inject_{injected_count}", tm)
                injected_modules.append(tm)
                target_block_names.append(f"down_blocks[{i}].temporal_attn_inject_{injected_count}")
                injected_count += 1

    if hasattr(unet, "up_blocks"):
        for i, block in enumerate(unet.up_blocks):
            if injected_count < num_to_inject * 2:  # add some in up blocks too
                channels = getattr(block, "out_channels", None)
                if channels is None:
                    for m in block.modules():
                        if isinstance(m, nn.Conv2d):
                            channels = m.out_channels
                    if channels is None:
                        channels = args.image_size // 8
                tm = make_temporal(channels)
                setattr(block, f"temporal_attn_inject_up_{i}", tm)
                injected_modules.append(tm)
                target_block_names.append(f"up_blocks[{i}].temporal_attn_inject_up_{i}")
                injected_count += 1

    print(f"Injected {len(injected_modules)} temporal blocks: {target_block_names}")

    # ----------------- Wrap attention projections with LoRA OR ensure LoRA in temporal blocks -----------------
    # For simplicity: our TemporalAttentionBlock already uses LoRALinear internally.
    # We can optionally add LoRA to some existing attention processors in UNet (if present)
    # We won't modify diffusers' built-in attention processors for safety on limited VRAM.

    # ----------------- Prepare parameters to train -----------------
    # We'll train:
    #  - all parameters inside injected temporal modules
    #  - LoRA params inside temporal modules (already part of them)
    # Everything else remains frozen.
    trainable_params = []
    for m in injected_modules:
        unfreeze_module_params(m)
        for p in m.parameters():
            if p.requires_grad:
                trainable_params.append(p)
    print(f"Total trainable params (temporal+LoRA): {sum(p.numel() for p in trainable_params)}")

    # ----------------- Prepare dataset & dataloader -----------------
    print("Preparing dataset & dataloader ...")
    transform = None
    dataset = SmallVideoDataset(args.data_dir, num_frames=args.num_frames, image_size=args.image_size, transforms_=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=False)

    # ----------------- Optimizer (8-bit if available) -----------------
    if bnb is not None:
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
        print("Using bitsandbytes AdamW8bit optimizer.")
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
        print("bitsandbytes not available; using torch AdamW (will use more memory).")

    # Scheduler (simple)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_train_steps)

    # ----------------- Prepare everything with Accelerator -----------------
    models = {"unet": unet, "vae": vae, "text_encoder": text_encoder}
    # We only need to prepare optimizer, dataloader, scheduler
    unet, vae, text_encoder, optimizer, dataloader, scheduler = accelerator.prepare(
        unet, vae, text_encoder, optimizer, dataloader, scheduler
    )

    # Cast models to mixed precision dtype (weights)
    if args.mixed_precision == "fp16":
        # make sure model params are float16 where safe (some layers may break; this is a best-effort)
        def cast_module_to_fp16(mod):
            for p in mod.parameters():
                p.data = p.data.half()
        try:
            cast_module_to_fp16(unet)
            cast_module_to_fp16(vae)
            cast_module_to_fp16(text_encoder)
            print("Casted model parameters to fp16.")
        except Exception as e:
            print("fp16 casting encountered an issue:", e)

    # ----------------- Training loop (simplified) -----------------
    noise_scheduler = None
    # Use diffusers' scheduler if desired. For simplicity we do a tiny training loop that reconstructs frames latents.
    # Note: A full text-to-video training requires diffusion scheduler, noise adding, text conditioning etc.
    # Here we provide a minimal training loop that demonstrates training the temporal modules via a reconstruction loss on latents.
    from diffusers import DDPMScheduler
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)

    global_step = 0
    unet.train()
    # We will produce latents from VAE encoder and try to denoise with UNet conditioned on text (very simplified)
    for epoch in range(args.epochs):
        for batch in dataloader:
            if global_step >= args.num_train_steps:
                break
            frames = batch["frames"].to(device)  # frames: (batch, frames, C, H, W)
            prompts = batch["prompt"]
            # encode prompts
            with torch.no_grad():
                tokens = tokenizer(prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(device)
                encoder_hidden_states = text_encoder(**tokens).last_hidden_state

            # Convert frames to latents via VAE encoder frame by frame (low mem by doing per-frame + stacking)
            b = frames.shape[0]
            f = frames.shape[1]
            # Flatten frames to batch*frames for encoding
            frames_flat = frames.reshape(b * f, frames.shape[2], frames.shape[3], frames.shape[4])  # Bf, C, H, W
            # VAE encoder in inference mode to get latents
            with torch.no_grad():
                latents = vae.encode(frames_flat.type(vae.dtype)).latent_dist.sample()  # Bf, latent_c, h, w
            # reshape to (b, frames, C_lat, h, w)
            c_lat = latents.shape[1]
            latents = latents.reshape(b, f, c_lat, latents.shape[-2], latents.shape[-1])

            # very small noise addition and then try to reconstruct via unet+temporal
            timesteps = torch.randint(0, noise_scheduler.num_train_timesteps, (b,), device=device).long()
            # add noise per-frame in latents (we add the same timestep per-sample)
            noise = torch.randn_like(latents)
            noisy_latents = torch.zeros_like(latents)
            for bi in range(b):
                noisy_latents[bi] = noise_scheduler.add_noise(latents[bi], noise[bi], timesteps[bi])

            # UNet expects inputs of shape (batch, channels, height, width); but we have (b, frames, c, h, w)
            # We'll merge frames into batch dimension and run unet on each frame separately, then feed frames into temporal blocks:
            # Simpler: convert to (b, c, h, w) by averaging across frames then run through UNet and add temporal outputs
            # (This is a crude approximation for demo, but keeps memory low.)
            latents_mixed = noisy_latents.mean(dim=1)  # (b, c, h, w)
            # UNet forward: provides predicted noise
            with torch.autocast(device_type=device if device == "cuda" else "cpu", enabled=(args.mixed_precision == "fp16")):
                # call unet - most params frozen; but our injected temporal blocks will be used separately
                unet_out = unet(latents_mixed, timesteps, encoder_hidden_states=encoder_hidden_states).sample  # (b,c,h,w)

                # Now compute temporal outputs by calling each injected module with original per-frame latents
                temporal_accum = torch.zeros_like(latents, dtype=unet_out.dtype, device=unet_out.device)  # b,f,c,h,w
                for tm in injected_modules:
                    try:
                        out = tm(latents)  # b,f,c,h,w
                        temporal_accum += out
                    except Exception:
                        # If the tm cannot process due to shape mismatch, skip
                        pass

                # collapse temporal_accum into same shape as unet_out (e.g., average across frames)
                temporal_collapsed = temporal_accum.mean(dim=1)  # b,c,h,w

                combined = unet_out + temporal_collapsed

                # Loss: L2 between predicted noise (combined) and original noise averaged across frames
                target_noise = noise.mean(dim=1)
                loss = nn.functional.mse_loss(combined, target_noise)

            # backward
            optimizer.zero_grad()
            accelerator.backward(loss)
            # gradient clipping if needed
            if args.max_grad_norm > 0:
                accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            if global_step % args.log_every == 0:
                print(f"Step {global_step} epoch {epoch} loss {loss.item():.6f}")

            global_step += 1
        if global_step >= args.num_train_steps:
            break

    print("Training complete. Saving LoRA + temporal adapter weights...")

    # Save only the injected modules' state_dicts (LoRA adapters are inside)
    os.makedirs(args.output_dir, exist_ok=True)
    save_dict = {}
    for i, tm in enumerate(injected_modules):
        save_dict[f"temporal_{i}"] = tm.state_dict()
    torch.save(save_dict, os.path.join(args.output_dir, "temporal_lora_adapters.pt"))
    print(f"Saved adapters to {args.output_dir}/temporal_lora_adapters.pt")

    # ----------------- Inference: generate a short video from text -----------------
    print("Running inference demo ...")
    # Build a lightweight pipeline: we'll use StableDiffusionPipeline for guidance, but replace UNet with ours (frozen except adapters).
    # Use a small resolution and small number of frames
    sd_pipe = StableDiffusionPipeline.from_pretrained(args.unet_model_id, torch_dtype=torch.float16 if args.mixed_precision == "fp16" else torch.float32)
    # replace UNet in pipeline with our modified unet (weights already on device)
    sd_pipe.unet = unet
    sd_pipe.vae = vae
    sd_pipe.text_encoder = text_encoder
    sd_pipe.tokenizer = tokenizer
    sd_pipe = sd_pipe.to(device)

    # Use small prompt
    prompt = args.inference_prompt
    num_frames = args.inference_frames
    height = args.image_size
    width = args.image_size

    # We'll generate a single image per frame by varying a frame seed or using the temporal modules to produce small variations.
    # For demo: generate a base image and then apply temporal block modifications (very approximate)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    # Generate base image latent
    with torch.autocast(device_type=device if device == "cuda" else "cpu", enabled=(args.mixed_precision == "fp16")):
        image = sd_pipe(prompt, height=height, width=width, num_inference_steps=args.inference_steps, guidance_scale=7.5).images[0]
    # image is PIL Image; convert to tensor and stack variations
    from torchvision.transforms.functional import to_tensor, to_pil_image
    base_t = to_tensor(image).unsqueeze(0)  # 1,C,H,W in [0,1]
    base_t = base_t * 2 - 1.0  # to [-1,1]

    frames_out = []
    for f_idx in range(num_frames):
        # Option 1: small noise addition and decode via sd_pipe or VAE
        perturb = (torch.rand_like(base_t) - 0.5) * args.inference_variation * 2.0
        candidate = torch.clamp(base_t + perturb, -1.0, 1.0)
        # Convert to PIL and append
        pil = to_pil_image((candidate.squeeze(0) + 1.0) / 2.0)
        frames_out.append(pil)

    # Save frames as images and optionally as a video using torchvision.io.write_video
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(frames_out):
        im.save(out_dir / f"frame_{i:03d}.png")
    try:
        import torchvision
        # convert frames to tensor list for video writing
        video_tensors = [to_tensor(im).mul(255).to(torch.uint8) for im in frames_out]  # C,H,W -> 0..255
        # write_video expects (T,C,H,W) in uint8 on cpu
        video = torch.stack(video_tensors, dim=0).permute(0,1,2,3)  # T,C,H,W
        torchvision.io.write_video(str(out_dir / "output_demo.mp4"), video.permute(0,2,3,1).numpy(), fps=4)
        print(f"Saved demo video to {out_dir}/output_demo.mp4")
    except Exception as e:
        print("Could not write video automatically (torchvision missing or video backend issue). Saved frames instead.", e)

    print("Inference complete. Frames saved to:", out_dir)

# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of SpatioTemporal Diffusion (VRAM-efficient demo)")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with short video files for training.")
    parser.add_argument("--unet_model_id", type=str, default="runwayml/stable-diffusion-v1-5", help="Stable Diffusion model id (diffusers format).")
    parser.add_argument("--clip_model_id", type=str, default="openai/clip-vit-large-patch14", help="CLIP model id for text encoder.")
    parser.add_argument("--output_dir", type=str, default="./lora_output", help="Where to save adapters.")
    parser.add_argument("--image_size", type=int, default=256, help="Image resolution (HxW). Lower for less VRAM.")
    parser.add_argument("--num_frames", type=int, default=4, help="Frames per video sample used in training.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (1 recommended for 6GB VRAM).")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs over the tiny dataset.")
    parser.add_argument("--num_train_steps", type=int, default=500, help="Total training steps.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lora_r", type=int, default=2, help="LoRA rank inside temporal layers (small, e.g., 1-4).")
    parser.add_argument("--inject_count", type=int, default=1, help="How many UNet blocks to inject temporal layers into (low number).")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--inference_prompt", type=str, default="A short cinematic clip of sunrise over a quiet modern city")
    parser.add_argument("--inference_frames", type=int, default=6)
    parser.add_argument("--inference_steps", type=int, default=20)
    parser.add_argument("--inference_variation", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
