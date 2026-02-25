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
    Load pretrained SwinIR model for Stage 1 restoration (IRM generation).
    SwinIR upscales low-resolution histology images by 4x.
    Model is frozen and used only for generating IRM condition.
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

    # Initialize SwinIR with 4x upscaling configuration
    model = SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],  # 6 Swin Transformer blocks per stage
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    # Load pretrained weights
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["params"] if "params" in state else state, strict=True)
    
    # Freeze SwinIR - it should not be trained
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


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
    Main training module implementing the two-branch ControlNet architecture.
    
    Architecture:
    1. Fixed Branch: Pretrained VAE + UNet from Stable Diffusion 2.1 (frozen)
    2. Trainable Branch: IRControlNet (Fcond) - copy of UNet encoder + middle block
    3. Condition: cRM = VAE.encode(IRM) where IRM = SwinIR(LR)
    4. Loss: MSE between real noise ε and predicted noise εθ
    """
    def __init__(self, model_id, swinir_ckpt, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()

        # Load Stable Diffusion 2.1 components (fixed denoiser branch)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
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

    def _compute_diffusion_loss(self, batch, stage="train"):
        """
        Shared loss computation for train/validation.

        Pipeline:
        1. Generate IRM from low-res input using SwinIR (frozen)
        2. Encode both HR and IRM to latent space using VAE (frozen)
        3. Add noise to HR latent to get noisy latent zt
        4. Concatenate zt with condition cRM
        5. Forward through ControlNet to get control signals
        6. Forward through UNet with control signals to predict noise
        7. Compute MSE loss between predicted and actual noise
        """
        lr = batch["lr"]  # Low-resolution input image
        hr = batch["hr"]  # High-resolution ground truth image

        # STAGE 1: Generate restored image IRM using pretrained SwinIR (frozen)
        with torch.no_grad():
            irm = self.swinir(lr)
            irm = irm.clamp(0.0, 1.0)  # Ensure output is in valid range
        self._assert_finite("irm", irm)

        # Apply Rule of 64: Pad images to ensure dimensions are multiples of 64
        # This ensures VAE latents are multiples of 8 (compression ratio 8:1)
        hr, pad = _pad_to_multiple(hr, 64)
        irm, _ = _pad_to_multiple(irm, 64)

        # STAGE 2: Encode images to latent space using VAE (frozen)
        with torch.no_grad():
            hr_latent = self._encode_vae(hr)      # Ground truth latent
            c_rm = self._encode_vae(irm)          # Condition latent cRM = E(IRM)
        self._assert_finite("hr_latent", hr_latent)
        self._assert_finite("c_rm", c_rm)

        # STAGE 3: Add noise to ground truth latent (forward diffusion process)
        noise = torch.randn_like(hr_latent)  # Sample Gaussian noise ε
        bsz = hr_latent.shape[0]
        # Sample random timesteps t from [0, num_train_timesteps)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=hr_latent.device
        ).long()
        # Apply noise according to noise schedule: zt = sqrt(αt) * z0 + sqrt(1-αt) * ε
        noisy_latents = self.noise_scheduler.add_noise(hr_latent, noise, timesteps)
        self._assert_finite("noisy_latents", noisy_latents)

        # STAGE 4: Concatenate noisy latent with condition latent
        # zt' = cat(zt, cRM) along channel dimension: [B, 4, H, W] + [B, 4, H, W] = [B, 8, H, W]
        concat_latents = torch.cat([noisy_latents, c_rm], dim=1)
        
        # Prepare empty text conditioning (required by UNet architecture)
        cond = self.empty_prompt_embeds.to(hr_latent.device).repeat(bsz, 1, 1)

        # STAGE 5: Forward through ControlNet (trainable branch)
        # Returns control signals for skip connections and middle block
        control_down, control_mid = self.controlnet(concat_latents, timesteps, cond)

        # STAGE 6: Forward through UNet (fixed branch) with control signals
        # Control signals are added to UNet features via + operation
        noise_pred = self.unet(
            noisy_latents,  # Only pass noisy latent to UNet (not concatenated)
            timesteps,
            encoder_hidden_states=cond,
            down_block_additional_residuals=control_down,  # Inject control to skip connections
            mid_block_additional_residual=control_mid,     # Inject control to middle block
        ).sample
        self._assert_finite("noise_pred", noise_pred)

        # STAGE 7: Compute LCDM loss - MSE between predicted and actual noise
        # Loss = E[||ε - εθ(zt, c, t, cRM)||²]
        loss = F.mse_loss(noise_pred, noise)
        self._assert_finite(f"{stage}_loss", loss)

        return loss

    def training_step(self, batch, batch_idx):
        """Single training step implementing the LCDM loss function."""
        loss = self._compute_diffusion_loss(batch, stage="train")
        bsz = batch["hr"].shape[0]
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=bsz)
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step on held-out data."""
        loss = self._compute_diffusion_loss(batch, stage="val")
        bsz = batch["hr"].shape[0]
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bsz)
        return loss