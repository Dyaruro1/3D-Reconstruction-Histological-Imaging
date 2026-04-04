import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=256, spatial_size=32):
        super().__init__()
        dim_half = d_model // 2
        freqs = 1.0 / (10000.0 ** (torch.arange(dim_half, dtype=torch.float32) / dim_half))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )
        self.spatial_size = spatial_size

    def forward(self, t_scalar, batch_size, device):
        t = torch.tensor(t_scalar, device=device)
        embed = torch.cat([torch.sin(t * self.freqs), torch.cos(t * self.freqs)])
        embed = self.mlp(embed)
        embed = embed.view(1, 2, 1, 1).expand(batch_size, 2, self.spatial_size, self.spatial_size)
        return embed.contiguous()


class HistoInterpDecoder(nn.Module):
    def __init__(self, spatial_size=32, num_ddim_steps=8):
        super().__init__()
        from diffusers import DDIMScheduler, UNet2DConditionModel

        self.pos_enc = PositionalEncoding(256, spatial_size)
        self.cond_proj = nn.Linear(6, 512)

        self.unet = UNet2DConditionModel(
            sample_size=spatial_size,
            in_channels=13,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(64, 128, 256, 256),
            down_block_types=(
                "DownBlock2D",
                "AttnDownBlock2D",
                "AttnDownBlock2D",
                "AttnDownBlock2D",
            ),
            up_block_types=(
                "AttnUpBlock2D",
                "AttnUpBlock2D",
                "AttnUpBlock2D",
                "UpBlock2D",
            ),
            cross_attention_dim=512,
        )

        self.scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            clip_sample=True,
            set_alpha_to_one=False,
        )
        self.scheduler.set_timesteps(num_ddim_steps)
        self.num_steps = num_ddim_steps
        self.spatial_size = spatial_size

    def forward_train(self, x0, condition, flow_down):
        b, _, _, _ = x0.shape
        device = x0.device

        t_embed = self.pos_enc(0.5, b, device)

        x0_down = F.interpolate(
            x0,
            size=(self.spatial_size, self.spatial_size),
            mode="bilinear",
            align_corners=False,
        )

        timesteps = torch.randint(0, 1000, (b,), device=device, dtype=torch.long)

        noise = torch.randn_like(x0_down)
        x_noisy = self.scheduler.add_noise(x0_down, noise, timesteps)

        model_input = torch.cat([x_noisy, condition, t_embed, flow_down], dim=1)

        cond_flat = condition.flatten(2).permute(0, 2, 1)
        cond_proj = self.cond_proj(cond_flat)

        noise_pred = self.unet(
            model_input,
            timesteps,
            encoder_hidden_states=cond_proj,
        ).sample

        return noise_pred, noise

    @torch.no_grad()
    def forward_inference(self, condition, flow_down, device):
        b = condition.shape[0]

        t_embed = self.pos_enc(0.5, b, device)

        x = torch.randn(b, 3, self.spatial_size, self.spatial_size, device=device)

        cond_flat = condition.flatten(2).permute(0, 2, 1)
        cond_proj = self.cond_proj(cond_flat)

        for t in self.scheduler.timesteps:
            model_input = torch.cat([x, condition, t_embed, flow_down], dim=1)
            t_batch = t.expand(b).to(device)
            noise_pred = self.unet(
                model_input,
                t_batch,
                encoder_hidden_states=cond_proj,
            ).sample
            x = self.scheduler.step(noise_pred, t, x).prev_sample

        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        return x.clamp(-1, 1)
