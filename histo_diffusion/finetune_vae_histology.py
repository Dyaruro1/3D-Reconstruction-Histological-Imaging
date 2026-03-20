"""
finetune_vae_histology.py
=========================
Fine-tuning del VAE de Stable Diffusion 2.1 para imágenes histológicas
de próstata H&E, adaptado al dataset:
    /teamspace/lightning_storage/C001B_stained/HE False-Colorized XY/
    Imágenes: 0001.tiff, 0002.tiff, ..., NNNN.tiff
    Resolución original: 1025x717 → trabajamos con crops 512x512
    Condiciones: escaneado único, uniforme (sin normalización de tintura necesaria)

Estrategia: Fine-tuning SOLO del Decoder (Opción A)
    - El Encoder y quant_conv quedan CONGELADOS
    - El espacio latente z no cambia → el ControlNet existente sigue compatible
    - VRAM estimada: ~10-14 GB en bf16 con batch=2

Uso:
    python finetune_vae_histology.py \
        --data_dir "/teamspace/lightning_storage/C001B_stained/HE False-Colorized XY/" \
        --output_dir "./checkpoints/vae_histo" \
        --max_steps 10000 \
        --batch_size 2 \
        --lr 1e-5
"""

import argparse
import random
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from diffusers import AutoencoderKL
from PIL import Image
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATASET
# ══════════════════════════════════════════════════════════════════════════════

class ZStackDataset(Dataset):
    """
    Carga los slices Z ordenados por índice numérico.
    Por cada slice extrae UN SOLO crop 512x512 centrado en el tejido.

    Estrategia de crop tissue-aware:
        1. Convertir imagen a escala de grises
        2. Crear máscara binaria: píxeles < 220 = tejido (fondo blanco > 220)
        3. Calcular centroide de la máscara de tejido
        4. Centrar el crop 512x512 en ese centroide
        5. Añadir jitter aleatorio pequeño (±30px) para variación entre epochs
           sin salirse del tejido

    Por qué un solo crop por imagen:
        - Las últimas ~1000 slices tienen 30-40% fondo blanco
        - Crops aleatorios desperdiciarían capacidad del modelo en fondo vacío
        - El centroide de tejido es robusto al pequeño desplazamiento Z (~50-100px)
        - 10,000+ slices × 1 crop = dataset más que suficiente para fine-tuning

    Estructura esperada:
        data_dir/
            0001.tiff
            0002.tiff
            ...
    """

    # Umbral de gris para separar tejido de fondo blanco
    TISSUE_THRESHOLD = 220
    # Mínimo % de tejido requerido en el crop final
    MIN_TISSUE_RATIO = 0.40
    # Jitter máximo en píxeles para variación entre epochs
    CENTROID_JITTER  = 30

    def __init__(
        self,
        data_dir: str,
        crop_size: int = 512,
        augment: bool = True,
    ):
        self.data_dir  = Path(data_dir)
        self.crop_size = crop_size
        self.augment   = augment

        # Ordenar por índice numérico (0001, 0002, ...)
        self.paths = sorted(
            self.data_dir.glob("*.tiff"),
            key=lambda p: int(p.stem)
        )
        assert len(self.paths) > 0, \
            f"No se encontraron .tiff en {data_dir}"

        print(f"[Dataset] {len(self.paths)} slices encontrados")
        print(f"[Dataset] 1 crop tissue-aware por slice")
        print(f"[Dataset] Samples por epoch: {len(self.paths)}")

        # Augmentación — solo flips y rotaciones 90°
        # NO ColorJitter: destruiría la información de tinción H&E
        aug_list = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomApply(
                [transforms.RandomRotation((90, 90))], p=0.5
            ),
        ]
        self.augment_tf = transforms.Compose(aug_list) if augment else None

        # Normalización estándar SD: [0,1] → [-1,1]
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx])
        img = self._normalize_tiff(img)
        img = self._tissue_aware_crop(img)

        if self.augment and self.augment_tf is not None:
            img = self.augment_tf(img)

        return self.to_tensor(img)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_tiff(img: Image.Image) -> Image.Image:
        """Convierte cualquier TIFF (8 o 16-bit, cualquier modo) a RGB uint8."""
        arr = np.array(img)
        if arr.dtype == np.uint16:
            arr = (arr / 65535.0 * 255).astype(np.uint8)
            img = Image.fromarray(arr)
        return img.convert("RGB")

    def _tissue_aware_crop(self, img: Image.Image) -> Image.Image:
        """
        Extrae un crop 512x512 centrado en el tejido.

        Algoritmo:
            1. Máscara de tejido por umbral de gris
            2. Si hay tejido suficiente → centroide + jitter suave
            3. Si NO hay tejido suficiente (slice casi vacío) → centro geométrico
            4. Clampear coordenadas para no salirse de la imagen
        """
        size = self.crop_size
        w, h = img.size  # 1025 x 717 típicamente

        # Convertir a gris para detectar tejido
        gray = np.array(img.convert("L"))           # HxW uint8
        tissue_mask = gray < self.TISSUE_THRESHOLD  # True = tejido

        tissue_ratio = tissue_mask.mean()

        if tissue_ratio >= 0.05:
            # ── Caso normal: hay tejido, calcular centroide ──────────────────
            ys, xs = np.where(tissue_mask)
            cx = int(xs.mean())   # centroide X en píxeles de imagen
            cy = int(ys.mean())   # centroide Y en píxeles de imagen

            # Jitter pequeño para variación entre epochs
            # Bounded para no alejarnos demasiado del tejido
            jitter_x = random.randint(-self.CENTROID_JITTER,
                                       self.CENTROID_JITTER)
            jitter_y = random.randint(-self.CENTROID_JITTER,
                                       self.CENTROID_JITTER)
            cx += jitter_x
            cy += jitter_y
        else:
            # ── Caso borde/vacío: usar centro geométrico de la imagen ────────
            cx, cy = w // 2, h // 2

        # Calcular esquina superior izquierda del crop centrado en (cx, cy)
        x0 = cx - size // 2
        y0 = cy - size // 2

        # Clampear para no salirse de los bordes
        x0 = max(0, min(x0, w - size))
        y0 = max(0, min(y0, h - size))

        crop = img.crop((x0, y0, x0 + size, y0 + size))

        # Verificación final: si el crop tiene muy poco tejido
        # (puede ocurrir en slices extremos del z-stack)
        # hacer un último intento con el centro geométrico puro
        crop_gray  = np.array(crop.convert("L"))
        crop_ratio = (crop_gray < self.TISSUE_THRESHOLD).mean()

        if crop_ratio < self.MIN_TISSUE_RATIO:
            x0 = max(0, min(w // 2 - size // 2, w - size))
            y0 = max(0, min(h // 2 - size // 2, h - size))
            crop = img.crop((x0, y0, x0 + size, y0 + size))

        return crop


# ══════════════════════════════════════════════════════════════════════════════
# 2. PÉRDIDAS
# ══════════════════════════════════════════════════════════════════════════════

class PerceptualLoss(nn.Module):
    """
    Pérdida perceptual con VGG16 preentrenado.

    Por qué es crítica para histología:
        - MSE en píxeles castiga igual bordes de glándulas que fondo vacío
        - Las features de VGG relu2_2 y relu3_3 capturan texturas finas
          (núcleos, membrana basal, estroma) que son diagnósticamente relevantes
        - Mejora la nitidez de la reconstrucción vs MSE puro

    Las features se extraen en float32 independientemente de la precisión
    del VAE para evitar inestabilidad numérica en la pérdida.
    """

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features

        # relu2_2 → texturas finas (núcleos, bordes glandulares)
        self.slice1 = nn.Sequential(*list(vgg)[:9]).eval()
        # relu3_3 → estructuras de nivel medio (lúmenes, patrón glandular)
        self.slice2 = nn.Sequential(*list(vgg)[9:16]).eval()

        for p in self.parameters():
            p.requires_grad = False

        # Estadísticas ImageNet para renormalizar
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer(
            "std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """[-1,1] → ImageNet normalization, float32"""
        x = x.float() * 0.5 + 0.5          # → [0,1]
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        pred_n   = self._preprocess(pred)
        target_n = self._preprocess(target)

        # slice1: imagen (3ch) → features relu2_2 (128ch)
        # slice2: features relu2_2 (128ch) → features relu3_3 (256ch)
        # slice2 recibe la SALIDA de slice1, no la imagen original
        feat1_pred   = self.slice1(pred_n)
        feat1_target = self.slice1(target_n)
        feat2_pred   = self.slice2(feat1_pred)
        feat2_target = self.slice2(feat1_target)

        loss = (F.l1_loss(feat1_pred, feat1_target) +
                F.l1_loss(feat2_pred, feat2_target))
        return loss


def kl_divergence_loss(posterior) -> torch.Tensor:
    """
    Regularización KL para mantener el espacio latente gaussiano.

    Sin esto el decoder puede aprender a ignorar z y colapsar
    a una solución degenerada (posterior collapse).
    El peso w_kl debe ser muy pequeño (1e-6) para no sobreregularizar.
    """
    return posterior.kl().mean()


# ══════════════════════════════════════════════════════════════════════════════
# 3. UTILIDADES
# ══════════════════════════════════════════════════════════════════════════════

def get_dtype(precision: str) -> torch.dtype:
    return {"bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32}[precision]


def save_reconstruction_grid(vae, batch, step, output_dir, device, dtype):
    """Guarda una grilla de orig vs reconstruido para inspección visual."""
    try:
        from torchvision.utils import save_image
    except ImportError:
        return

    vae.eval()
    with torch.no_grad():
        x = batch[:4].to(device, dtype=dtype)
        z = vae.encode(x).latent_dist.mode()
        rec = vae.decode(z).sample.clamp(-1, 1)

    # Desnormalizar a [0,1]
    imgs = torch.cat([x.float(), rec.float()], dim=0) * 0.5 + 0.5
    save_image(imgs, Path(output_dir) / f"recon_step{step:06d}.png",
               nrow=4, padding=2)
    vae.train()


def compute_ssim_batch(pred_np: np.ndarray,
                       target_np: np.ndarray) -> float:
    """SSIM promedio sobre un batch. Arrays en [0,1] HWC."""
    from skimage.metrics import structural_similarity
    scores = []
    for p, t in zip(pred_np, target_np):
        s = structural_similarity(p, t, channel_axis=2, data_range=1.0)
        scores.append(s)
    return float(np.mean(scores))


# ══════════════════════════════════════════════════════════════════════════════
# 4. ENTRENAMIENTO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = get_dtype(args.precision)
    print(f"Device: {device} | Precision: {args.precision} | dtype: {dtype}")

    # ── 4.1 Cargar VAE ────────────────────────────────────────────────────────
    print(f"\nCargando VAE desde: {args.model_id}")
    vae = AutoencoderKL.from_pretrained(args.model_id)
    vae = vae.to(device, dtype=dtype)

    # ── 4.2 Congelar Encoder (Estrategia A) ───────────────────────────────────
    # Congelamos: encoder + quant_conv (proyección pre-latente)
    # Entrenamos: decoder + post_quant_conv (proyección post-latente)
    for p in vae.encoder.parameters():
        p.requires_grad = False
    for p in vae.quant_conv.parameters():
        p.requires_grad = False

    trainable_params = (list(vae.decoder.parameters()) +
                        list(vae.post_quant_conv.parameters()))

    n_total     = sum(p.numel() for p in vae.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in trainable_params)  / 1e6
    print(f"Parámetros totales VAE:      {n_total:.1f}M")
    print(f"Parámetros entrenables:      {n_trainable:.1f}M  "
          f"({100*n_trainable/n_total:.1f}%)")

    # ── 4.3 Pérdidas ──────────────────────────────────────────────────────────
    perceptual_loss_fn = PerceptualLoss().to(device)

    # ── 4.4 Dataset y DataLoaders ─────────────────────────────────────────────
    # Obtener lista completa de paths ordenada
    full_dataset = ZStackDataset(args.data_dir, crop_size=512, augment=False)

    # Split 90/10 estricto por SLICE para evitar data leakage
    # Los últimos slices (mayor % de fondo blanco) van a validación →
    # el modelo se evalúa en la condición más difícil
    n_slices       = len(full_dataset.paths)
    n_val_slices   = max(1, int(n_slices * 0.10))
    n_train_slices = n_slices - n_val_slices

    train_paths = full_dataset.paths[:n_train_slices]
    val_paths   = full_dataset.paths[n_train_slices:]

    # Train: augmentación activada, jitter de centroide activo
    train_dataset = ZStackDataset(args.data_dir, crop_size=512, augment=True)
    train_dataset.paths = train_paths

    # Val: sin augmentación, crop determinístico al centroide exacto
    val_dataset = ZStackDataset(args.data_dir, crop_size=512, augment=False)
    val_dataset.paths = val_paths

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=2, pin_memory=True
    )

    print(f"\nTrain slices: {len(train_paths)} | "
          f"Val slices: {len(val_paths)}")
    print(f"Train samples/epoch: {len(train_dataset)} | "
          f"Val samples: {len(val_dataset)}")

    # ── 4.5 Optimizador y Scheduler ───────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )

    # OneCycleLR con warmup del 5%
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.max_steps,
        pct_start=0.05,
        anneal_strategy="cos"
    )

    # ── 4.6 Output dir ────────────────────────────────────────────────────────
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reconstructions").mkdir(exist_ok=True)

    # ── 4.7 Loop principal ────────────────────────────────────────────────────
    print(f"\nIniciando fine-tuning por {args.max_steps} pasos")
    print(f"Batch size: {args.batch_size} | "
          f"Grad accum: {args.grad_accum} | "
          f"Batch efectivo: {args.batch_size * args.grad_accum}\n")

    vae.train()
    step = 0
    optimizer.zero_grad()
    best_val_ssim = 0.0

    train_iter = iter(train_loader)

    pbar = tqdm(total=args.max_steps, desc="Fine-tuning VAE")

    while step < args.max_steps:

        # Reiniciar iterador si se agota
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        x = batch.to(device, dtype=dtype)

        # ── Forward ──────────────────────────────────────────────────────────
        posterior = vae.encode(x).latent_dist

        # mode() en vez de sample() → más estable, menos varianza en pérdida
        z    = posterior.mode()
        x_rec = vae.decode(z).sample

        # ── Pérdidas ─────────────────────────────────────────────────────────
        loss_l1          = F.l1_loss(x_rec, x)
        loss_perceptual  = perceptual_loss_fn(x_rec, x)
        loss_kl          = kl_divergence_loss(posterior)

        loss = (args.w_recon      * loss_l1 +
                args.w_perceptual * loss_perceptual +
                args.w_kl         * loss_kl)

        # ── Backward con gradient accumulation ───────────────────────────────
        (loss / args.grad_accum).backward()

        if (step + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # ── Logging por consola ───────────────────────────────────────────────
        if step % 100 == 0:
            lr_now = scheduler.get_last_lr()[0]
            pbar.set_postfix({
                "l1":    f"{loss_l1.item():.4f}",
                "perc":  f"{loss_perceptual.item():.4f}",
                "kl":    f"{loss_kl.item():.2e}",
                "lr":    f"{lr_now:.2e}",
            })

        # ── Grilla de reconstrucción visual ───────────────────────────────────
        if step % 500 == 0 and step > 0:
            save_reconstruction_grid(
                vae, batch, step,
                out / "reconstructions", device, dtype
            )

        # ── Validación y checkpoint ───────────────────────────────────────────
        if step % args.val_every == 0 and step > 0:
            val_ssim = validate(vae, val_loader, device, dtype,
                                max_batches=20)
            print(f"\n[Val step {step}] SSIM = {val_ssim:.4f}")

            # Guardar el mejor modelo por SSIM
            if val_ssim > best_val_ssim:
                best_val_ssim = val_ssim
                vae.save_pretrained(out / "vae_histo_best")
                print(f"  → Nuevo mejor SSIM: {val_ssim:.4f} — checkpoint guardado")

            vae.train()

        # ── Checkpoint periódico ──────────────────────────────────────────────
        if step % args.save_every == 0 and step > 0:
            ckpt_path = out / f"vae_histo_step{step:06d}"
            vae.save_pretrained(ckpt_path)
            print(f"\n  [Checkpoint] Guardado: {ckpt_path}")

        step += 1
        pbar.update(1)

    pbar.close()

    # ── Guardar modelo final ──────────────────────────────────────────────────
    vae.save_pretrained(out / "vae_histo_final")
    print(f"\nFine-tuning completado.")
    print(f"Mejor SSIM de validación: {best_val_ssim:.4f}")
    print(f"Modelos guardados en: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. VALIDACIÓN
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def validate(vae, val_loader, device, dtype, max_batches: int = 20) -> float:
    """
    Calcula SSIM promedio en el conjunto de validación.
    Compara reconstrucción VAE vs imagen original.
    Un VAE bien fine-tuneado debe tener SSIM >= 0.85 en histología.
    """
    vae.eval()
    ssim_scores = []

    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break

        x    = batch.to(device, dtype=dtype)
        z    = vae.encode(x).latent_dist.mode()
        x_rec = vae.decode(z).sample.clamp(-1, 1)

        # Convertir a numpy [0,1] para skimage
        x_np   = (x.float().cpu().numpy()    * 0.5 + 0.5).clip(0, 1)
        rec_np = (x_rec.float().cpu().numpy() * 0.5 + 0.5).clip(0, 1)

        # HWC para skimage
        x_np   = x_np.transpose(0, 2, 3, 1)
        rec_np = rec_np.transpose(0, 2, 3, 1)

        score = compute_ssim_batch(rec_np, x_np)
        ssim_scores.append(score)

    return float(np.mean(ssim_scores)) if ssim_scores else 0.0


def compute_ssim_batch(pred_np, target_np):
    from skimage.metrics import structural_similarity
    scores = []
    for p, t in zip(pred_np, target_np):
        s = structural_similarity(p, t, channel_axis=2, data_range=1.0)
        scores.append(s)
    return float(np.mean(scores))


# ══════════════════════════════════════════════════════════════════════════════
# 6. INTEGRACIÓN: cómo usar el VAE fine-tuneado en tu pipeline
# ══════════════════════════════════════════════════════════════════════════════

def load_finetuned_vae(checkpoint_path: str,
                       device: str = "cuda",
                       dtype: torch.dtype = torch.bfloat16):
    """
    Carga el VAE fine-tuneado para usarlo en model.py.

    Uso en tu model.py existente:
        # Antes:
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse")

        # Después (solo cambia esta línea):
        from finetune_vae_histology import load_finetuned_vae
        vae = load_finetuned_vae("./checkpoints/vae_histo/vae_histo_best")
    """
    vae = AutoencoderKL.from_pretrained(checkpoint_path)
    vae = vae.to(device, dtype=dtype)
    vae.eval()

    # Congelar todo — en inferencia el VAE nunca debe actualizarse
    for p in vae.parameters():
        p.requires_grad = False

    return vae


# ══════════════════════════════════════════════════════════════════════════════
# 7. ARGPARSE
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tuning del VAE de SD2.1 para histología prostática")

    # Paths
    p.add_argument("--data_dir", type=str,
                   default="/teamspace/lightning_storage/C001B_stained/"
                           "HE False-Colorized XY/",
                   help="Carpeta con los .tiff del z-stack")
    p.add_argument("--output_dir", type=str,
                   default="./checkpoints/vae_histo",
                   help="Dónde guardar checkpoints")
    p.add_argument("--model_id", type=str,
                   default="stabilityai/sd-vae-ft-mse",
                   help="VAE publico sin autenticacion. Alternativa: stabilityai/sd-vae-ft-ema")

    # Hiperparámetros
    p.add_argument("--lr",          type=float, default=1e-5)
    p.add_argument("--batch_size",  type=int,   default=2)
    p.add_argument("--grad_accum",  type=int,   default=8,
                   help="Simula batch efectivo de batch_size * grad_accum")
    p.add_argument("--max_steps",   type=int,   default=10_000)


    # Pesos de pérdida
    p.add_argument("--w_recon",      type=float, default=1.0,
                   help="Peso de la pérdida L1 de reconstrucción")
    p.add_argument("--w_perceptual", type=float, default=0.5,
                   help="Peso de la pérdida perceptual VGG")
    p.add_argument("--w_kl",         type=float, default=1e-6,
                   help="Peso de la regularización KL (mantener muy bajo)")

    # Hardware
    p.add_argument("--precision", type=str, default="bf16",
                   choices=["bf16", "fp16", "fp32"],
                   help="bf16 para A100/H100, fp16 para GPUs consumer")

    # Logging / guardado
    p.add_argument("--val_every",  type=int, default=1000,
                   help="Validar cada N pasos")
    p.add_argument("--save_every", type=int, default=2000,
                   help="Guardar checkpoint cada N pasos")

    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = parse_args()

    # Reproducibilidad
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    train(args)
