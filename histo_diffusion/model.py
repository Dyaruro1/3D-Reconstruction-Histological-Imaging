import os
import sys
import copy
import importlib.util
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L

from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer


def _pad_to_multiple(x, multiple=64):
    """
    Pad input tensor to ensure dimensions are multiples of 64 (Rule of 64).
    This ensures VAE latents are multiples of 8 (64/8=8 compression ratio).
    """
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple  # Calculate padding needed for height
    pad_w = (multiple - w % multiple) % multiple  # Calculate padding needed for width
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)
    # Apply reflection padding to avoid border artifacts
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, (0, pad_w, 0, pad_h)


def _unpad(x, pad):
    """Remove padding applied by _pad_to_multiple to restore original dimensions."""
    left, right, top, bottom = pad
    if right == 0 and bottom == 0:
        return x
    return x[:, :, : x.shape[2] - bottom, : x.shape[3] - right]


def _zero_module(module):
    """
    Initialize all parameters of a module to zero.
    Critical for zero convolutions to prevent gradient noise at training start.
    """
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def load_swinir(checkpoint_path):
    """
    Load pretrained SwinIR model used as IRM prior generator.
    The model is frozen and only used to produce conditioning signals.
    """
    kair_root = os.environ.get("KAIR_ROOT", "")
    if not kair_root:
        raise RuntimeError("Set KAIR_ROOT to the folder that contains models/network_swinir.py")

    kair_root_path = Path(kair_root)
    candidates = [
        kair_root_path / "models" / "network_swinir.py",
        kair_root_path / "network_swinir.py",
    ]
    swinir_file = next((p for p in candidates if p.exists()), None)
    if swinir_file is None:
        raise FileNotFoundError(
            f"Could not find network_swinir.py under KAIR_ROOT={kair_root}. "
            f"Expected one of: {[str(p) for p in candidates]}"
        )

    spec = importlib.util.spec_from_file_location("kair_network_swinir", str(swinir_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {swinir_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    SwinIR = module.SwinIR

    state = torch.load(checkpoint_path, map_location="cpu")
    state_dict = state["params"] if "params" in state else state

    # Some checkpoints include shape-dependent buffers that are regenerated at runtime.
    # Drop them to avoid false mismatches across crop sizes/platforms.
    state_dict = {
        k: v for k, v in state_dict.items()
        if not (k.endswith("attn_mask") or k.endswith("relative_position_index"))
    }

    conv_first = state_dict.get("conv_first.weight")
    if conv_first is None:
        raise RuntimeError(
            f"Invalid SwinIR checkpoint (missing conv_first.weight): {checkpoint_path}"
        )

    conv_last = state_dict.get("conv_last.weight")
    out_chans = int(conv_last.shape[0]) if conv_last is not None else None

    in_chans = int(conv_first.shape[1])
    embed_dim = int(conv_first.shape[0])
    use_interpolation_mode = out_chans is not None and out_chans != in_chans
    has_sr_head = (
        "conv_before_upsample.0.weight" in state_dict
        or any(k.startswith("upsample.") for k in state_dict)
    )

    # Try likely variants in order; this supports both SR x4 and interpolation checkpoints.
    candidate_cfgs = []
    if has_sr_head:
        candidate_cfgs.append(dict(upsampler="pixelshuffle", upscale=4, interpolation=False))
    else:
        candidate_cfgs.append(
            dict(upsampler="", upscale=1, interpolation=use_interpolation_mode)
        )
    # Fallback to the other family in case checkpoint conventions differ.
    candidate_cfgs.append(
        dict(upsampler="", upscale=1, interpolation=use_interpolation_mode)
    )
    candidate_cfgs.append(dict(upsampler="pixelshuffle", upscale=4, interpolation=False))

    last_err = None
    model = None
    for cfg in candidate_cfgs:
        try:
            model = SwinIR(
                upscale=cfg["upscale"],
                in_chans=in_chans,
                out_chans=out_chans,
                img_size=64,
                window_size=8,
                img_range=1.0,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=embed_dim,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler=cfg["upsampler"],
                resi_connection="1conv",
                interpolation=cfg["interpolation"],
            )

            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            missing_core = [
                k for k in missing
                if not (k.endswith("attn_mask") or k.endswith("relative_position_index"))
            ]
            unexpected_core = [
                k for k in unexpected
                if not (k.endswith("attn_mask") or k.endswith("relative_position_index"))
            ]
            if missing_core or unexpected_core:
                raise RuntimeError(
                    f"SwinIR state mismatch. missing={missing_core[:10]} "
                    f"unexpected={unexpected_core[:10]}"
                )

            print(
                f"[SwinIR] loaded ckpt={checkpoint_path} "
                f"in_chans={in_chans} out_chans={out_chans} embed_dim={embed_dim} "
                f"upsampler='{cfg['upsampler']}' upscale={cfg['upscale']} "
                f"interpolation={cfg['interpolation']}"
            )
            break
        except Exception as e:
            last_err = e
            model = None

    if model is None:
        raise RuntimeError(
            f"Could not load SwinIR checkpoint with supported variants: {checkpoint_path}\n"
            f"Last error: {last_err}"
        )
    
    # Freeze SwinIR - it should not be trained
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_vae(model_id: str, vae_path: str | None = None) -> AutoencoderKL:
    """
    Load VAE either from a standalone finetuned directory or from SD pipeline.

    If `vae_path` is provided, it must point to a directory created with
    `AutoencoderKL.save_pretrained(...)`.
    """
    if vae_path:
        return AutoencoderKL.from_pretrained(vae_path)
    return AutoencoderKL.from_pretrained(model_id, subfolder="vae")


class IRControlNet(nn.Module):
    """
    ControlNet branch (Fcond) - trainable copy of UNet encoder + middle block.
    Processes concatenated latents [zt, cRM] and outputs control signals via zero convolutions.
    """
    def __init__(self, unet, concat_in_channels=8):
        super().__init__()
        
        # Copy time embedding components from pretrained UNet
        self.time_proj = copy.deepcopy(unet.time_proj)
        self.time_embedding = copy.deepcopy(unet.time_embedding)
        
        # Modified first conv: accepts concatenated latents (4 channels noisy + 4 channels condition = 8)
        self.conv_in = nn.Conv2d(concat_in_channels, unet.conv_in.out_channels, kernel_size=3, padding=1)
        with torch.no_grad():
            base_ch = unet.conv_in.in_channels  # Original 4 channels for noisy latent
            # Copy pretrained weights for first 4 channels (noisy latent)
            self.conv_in.weight[:, :base_ch].copy_(unet.conv_in.weight)
            # Initialize additional 4 channels (cRM) to zero - prevents gradient noise at start
            if concat_in_channels > base_ch:
                nn.init.zeros_(self.conv_in.weight[:, base_ch:])
            self.conv_in.bias.copy_(unet.conv_in.bias)

        # Copy encoder blocks and middle block from pretrained UNet (Fcond trainable branch)
        self.down_blocks = copy.deepcopy(unet.down_blocks)
        self.mid_block = copy.deepcopy(unet.mid_block)

        # These 1x1 convs connect ControlNet outputs to fixed UNet (initialized to zero)
        self._init_zero_convs(unet)

        # Ensure F_cond is fully trainable even when copied from a frozen UNet.
        # deepcopy preserves requires_grad=False flags from source parameters.
        for p in self.parameters():
            p.requires_grad = True

    def _init_zero_convs(self, unet):
        """
        Initialize zero convolutions for all skip connections and middle block.
        CRITICAL: Must be called during __init__ so optimizer registers these parameters.
        """
        self.controlnet_down_blocks = nn.ModuleList()
        
        # Create zero conv for each down block output (skip connections)
        # Number of zero convs matches UNet architecture
        total_down_blocks = len(unet.down_blocks)
        for i, down_block in enumerate(unet.down_blocks):
            # Get number of output channels for this block
            num_res_blocks = len(down_block.resnets)
            for j in range(num_res_blocks):
                out_channels = down_block.resnets[j].out_channels
                # Create 1x1 conv initialized to zero
                zero_conv = _zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=1))
                self.controlnet_down_blocks.append(zero_conv)
            
            # Add one more for the downsampler output if it exists
            if hasattr(down_block, 'downsamplers') and down_block.downsamplers is not None:
                out_channels = down_block.resnets[-1].out_channels
                zero_conv = _zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=1))
                self.controlnet_down_blocks.append(zero_conv)
        
        # Add initial conv_in output to the list
        self.controlnet_down_blocks.insert(0, 
            _zero_module(nn.Conv2d(unet.conv_in.out_channels, unet.conv_in.out_channels, kernel_size=1))
        )
        
        # Zero conv for middle block output  
        mid_channels = unet.mid_block.resnets[0].out_channels
        self.controlnet_mid_block = _zero_module(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1)
        )

    def forward(self, sample, timesteps, encoder_hidden_states):
        """
        Forward pass through ControlNet branch.
        
        Args:
            sample: Concatenated latents [zt, cRM] of shape (B, 8, H/8, W/8)
            timesteps: Diffusion timesteps t
            encoder_hidden_states: Text embeddings (empty prompt "" in this case)
            
        Returns:
            down_block_res_samples: List of control signals for skip connections
            mid_block_res_sample: Control signal for middle block
        """
        # Encode timestep to embedding
        timesteps = timesteps.to(sample.device)
        t_emb = self.time_proj(timesteps)  # Project timestep to higher dimension
        emb = self.time_embedding(t_emb)   # Apply MLP to get final time embedding

        # Process concatenated input through modified first conv
        sample = self.conv_in(sample)
        down_block_res_samples = [sample]  # Store first layer output

        # Process through encoder blocks (down blocks)
        for down_block in self.down_blocks:
            # Check if block has cross-attention (for text conditioning)
            if getattr(down_block, "has_cross_attention", False):
                sample, res_samples = down_block(
                    sample, emb, encoder_hidden_states=encoder_hidden_states
                )
            else:
                sample, res_samples = down_block(sample, emb)
            # Collect all residual outputs (skip connections)
            down_block_res_samples += list(res_samples)

        # Process through middle block
        if self.mid_block is not None:
            if getattr(self.mid_block, "has_cross_attention", False):
                sample = self.mid_block(sample, emb, encoder_hidden_states=encoder_hidden_states)
            else:
                sample = self.mid_block(sample, emb)

        # Apply zero convolutions to all outputs before sending to fixed UNet
        # This modulates the control signals (initialized to zero for stable training start)
        down_block_res_samples = [
            zero_conv(res) for zero_conv, res in zip(self.controlnet_down_blocks, down_block_res_samples)
        ]
        mid_block_res_sample = self.controlnet_mid_block(sample)
        
        return down_block_res_samples, mid_block_res_sample


class HistoDiffusionModule(L.LightningModule):
    """
    Shared interpolation backbone implementing the two-branch ControlNet setup.

    This module owns the frozen diffusion components (VAE, UNet, text encoder,
    scheduler), the frozen SwinIR prior, and the trainable IRControlNet branch.
    Interpolation-specific train/infer logic is defined in
    train_interpolation_diffusion.py.
    """
    def __init__(self, model_id, swinir_ckpt, lr=1e-4, vae_path: str | None = None):
        super().__init__()
        self.save_hyperparameters()

        # Load Stable Diffusion 2.1 components (fixed denoiser branch)
        self.vae = load_vae(model_id=model_id, vae_path=vae_path)
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
        self.noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        self.noise_scheduler.register_to_config(prediction_type="epsilon")

        # Freeze all pretrained components - they should NOT be trained
        for m in [self.vae, self.unet, self.text_encoder]:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

        # Load pretrained SwinIR for Stage 1 restoration (IRM generation)
        self.swinir = load_swinir(swinir_ckpt)

        # Initialize trainable ControlNet branch (Fcond)
        # concat_in_channels=8: 4 for noisy latent zt + 4 for condition latent cRM
        self.controlnet = IRControlNet(self.unet, concat_in_channels=8)

        # Prepare empty text prompt embeddings ("") for unconditional generation
        # Required for text-conditioned UNet even though we don't use text
        tokens = self.tokenizer(
            [""],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            empty_embeds = self.text_encoder(tokens.input_ids)[0]
        # Register as buffer (saved with model but not trainable)
        self.register_buffer("empty_prompt_embeds", empty_embeds, persistent=False)

    def configure_optimizers(self):
        """Use AdamW optimizer with conservative defaults for stable diffusion training."""
        return torch.optim.AdamW(
            self.controlnet.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
        )

    def _assert_finite(self, name, tensor):
        """Fail fast when a tensor becomes NaN/Inf to prevent silent training corruption."""
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"Non-finite tensor detected in {name}: "
                f"min={tensor.nan_to_num().min().item():.6f}, "
                f"max={tensor.nan_to_num().max().item():.6f}"
            )

    def _encode_vae(self, img):
        """
        Encode image to latent space using VAE encoder.
        
        Args:
            img: Image tensor in range [0, 1]
            
        Returns:
            latents: Encoded latent tensor scaled by VAE scaling factor (0.18215)
        """
        img = img * 2.0 - 1.0  # Normalize from [0,1] to [-1,1] for VAE
        posterior = self.vae.encode(img).latent_dist
        # Use posterior mode for lower variance and better numerical stability at training start.
        latents = posterior.mode()
        return latents * self.vae.config.scaling_factor  # Scale latents
