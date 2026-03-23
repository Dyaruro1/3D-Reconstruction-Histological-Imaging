"""
histo_perceptual_loss.py
========================
Pérdida perceptual específica para histología prostática H&E.

En lugar de usar VGG preentrenado en ImageNet (que no entiende tejido),
entrenamos un extractor de features con SimCLR directamente sobre tus
slices Z usando pares adyacentes como señal de supervisión.

FLUJO COMPLETO:
    1. train_histo_encoder()   → entrena y guarda el encoder H&E
    2. HistoPerceptualLoss      → úsala en lugar de PerceptualLoss en el VAE
                                  y en train_interpolation_diffusion.py

POR QUÉ FUNCIONA CON TUS DATOS:
    - Slices Z adyacentes (i, i+1) comparten arquitectura glandular
      pero difieren en textura fina de corte → par positivo perfecto
    - El encoder aprende: "glándulas = invariante, ruido de corte = variable"
    - Sin etiquetas, sin datos externos, 100% autosupervisado

USO:
    # Paso 1: entrenar el encoder (una sola vez, ~1h)
    python histo_perceptual_loss.py \
        --data_dir "/teamspace/lightning_storage/C001B_stained/HE False-Colorized XY/" \
        --encoder_out "./checkpoints/histo_encoder.pt"

    # Paso 2: usar en el fine-tuning del VAE (reemplaza PerceptualLoss)
    from histo_perceptual_loss import HistoPerceptualLoss
    perceptual_loss_fn = HistoPerceptualLoss("./checkpoints/histo_encoder.pt").to(device)

    # Paso 3: usar en train_interpolation_diffusion.py
    # Misma línea — la interfaz es idéntica a PerceptualLoss
"""

import argparse
import os
import random
import logging
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm


def setup_logger(log_path: Path) -> logging.Logger:
    """
    Configura logger que escribe simultaneamente a consola y archivo .log.
    El archivo se guarda en el mismo directorio que el encoder checkpoint.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("simclr")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # Handler consola
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Handler archivo
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%y-%m-%d %H:%M:%S")
    ch.setFormatter(fmt)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ══════════════════════════════════════════════════════════════════════════════
# 1. ENCODER BASE
# ══════════════════════════════════════════════════════════════════════════════

class HistoEncoder(nn.Module):
    """
    ResNet18 ligero como backbone del extractor de features.

    Por qué ResNet18 y no VGG:
        - Más rápido de entrenar desde cero en tu hardware
        - Features espacialmente más ricas (skip connections)
        - Fácil de congelar a distintas profundidades para la pérdida

    Extrae features de dos capas intermedias:
        layer2  → 128ch  → texturas finas (núcleos, membrana basal)
        layer3  → 256ch  → estructuras medias (lúmenes, patrón glandular)
    """

    def __init__(self, pretrained_imagenet: bool = False):
        super().__init__()
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained_imagenet else None
        )
        # Stem: conv1 + bn + relu + maxpool
        self.stem    = nn.Sequential(backbone.layer0 if hasattr(backbone, 'layer0')
                                     else nn.Sequential(backbone.conv1, backbone.bn1,
                                                        backbone.relu, backbone.maxpool))
        self.layer1  = backbone.layer1   # 64ch
        self.layer2  = backbone.layer2   # 128ch  ← features finas
        self.layer3  = backbone.layer3   # 256ch  ← features medias

        # Projection head para SimCLR (se descarta después del entrenamiento)
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward_features(self, x):
        """Devuelve features intermedias para la pérdida perceptual."""
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)   # 128ch — texturas finas
        f3 = self.layer3(f2)  # 256ch — estructuras medias
        return f2, f3

    def forward(self, x):
        """Forward para SimCLR: devuelve embedding proyectado normalizado."""
        _, f3 = self.forward_features(x)
        z = self.projector(f3)
        return F.normalize(z, dim=1)


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATASET DE PARES Z-ADYACENTES
# ══════════════════════════════════════════════════════════════════════════════

class AdjacentSlicePairDataset(Dataset):
    """
    Genera pares (anchor, positive) desde slices Z adyacentes.

    Lógica de pares:
        anchor   = crop tissue-aware del slice i
        positive = crop tissue-aware del slice i+1 (mismo tejido, corte siguiente)

    Esto es la señal de supervisión clave:
        - El modelo aprende que slices adyacentes son "similares"
          (misma arquitectura glandular)
        - Y que slices no adyacentes son "distintos"
          (otra región o estructura diferente)

    Por qué funciona con tu z-stack:
        - 0.4µm entre slices = cambio mínimo de estructura
        - Los pares adyacentes comparten glándulas, lúmenes, estroma
        - El modelo no puede "hacer trampa" con color porque
          la tinción es uniforme en tu dataset
    """

    TISSUE_THRESHOLD = 220
    CENTROID_JITTER  = 20   # menor que en VAE — queremos crops más consistentes

    def __init__(self, data_dir: str, crop_size: int = 224):
        self.paths = sorted(
            Path(data_dir).glob("*.tiff"),
            key=lambda p: int(p.stem)
        )
        # Pares válidos: (i, i+1) — excluye el último slice
        self.pairs = [(self.paths[i], self.paths[i + 1])
                      for i in range(len(self.paths) - 1)]

        self.crop_size = crop_size

        # Augmentación asimétrica SimCLR — crucial para que aprenda
        # features estructurales y no solo pixel-matching
        color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3,
            saturation=0.2, hue=0.05   # hue muy bajo — no destruir tinción H&E
        )
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
            transforms.RandomApply([color_jitter], p=0.6),
            transforms.RandomGrayscale(p=0.1),  # ocasionalmente en gris
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        print(f"[AdjacentPairs] {len(self.pairs)} pares de slices adyacentes")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path_a, path_b = self.pairs[idx]

        img_a = self._load_tiff(path_a)
        img_b = self._load_tiff(path_b)

        crop_a = self._tissue_crop(img_a)
        crop_b = self._tissue_crop(img_b)

        # Cada vista recibe augmentación independiente
        return self.aug(crop_a), self.aug(crop_b)

    @staticmethod
    def _load_tiff(path: Path) -> Image.Image:
        img = Image.open(path)
        arr = np.array(img)
        if arr.dtype == np.uint16:
            arr = (arr / 65535.0 * 255).astype(np.uint8)
            img = Image.fromarray(arr)
        return img.convert("RGB")

    def _tissue_crop(self, img: Image.Image) -> Image.Image:
        size = self.crop_size
        w, h = img.size
        gray = np.array(img.convert("L"))
        mask = gray < self.TISSUE_THRESHOLD

        if mask.mean() >= 0.05:
            ys, xs = np.where(mask)
            cx = int(xs.mean()) + random.randint(-self.CENTROID_JITTER,
                                                  self.CENTROID_JITTER)
            cy = int(ys.mean()) + random.randint(-self.CENTROID_JITTER,
                                                  self.CENTROID_JITTER)
        else:
            cx, cy = w // 2, h // 2

        x0 = max(0, min(cx - size // 2, w - size))
        y0 = max(0, min(cy - size // 2, h - size))
        return img.crop((x0, y0, x0 + size, y0 + size))


# ══════════════════════════════════════════════════════════════════════════════
# 3. PÉRDIDA SIMCLR (NT-Xent)
# ══════════════════════════════════════════════════════════════════════════════

class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss — pérdida estándar de SimCLR.

    Para un batch de N pares:
        - 2N embeddings en total
        - Para cada anchor z_i, el positivo es z_j (su par adyacente)
        - Los negativos son todos los otros 2(N-1) embeddings del batch

    Temperatura (tau):
        - Alta (0.5+): gradientes más suaves, aprendizaje más estable
        - Baja (0.05): gradientes más duros, representaciones más separadas
        - 0.1 es el sweet spot para histología en nuestra experiencia
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        B = z_a.shape[0]
        # Concatenar: [z_a_0, z_a_1, ..., z_b_0, z_b_1, ...]
        z = torch.cat([z_a, z_b], dim=0)           # [2B, D]

        # Matriz de similitud coseno (ya están normalizados)
        sim = torch.mm(z, z.T) / self.tau            # [2B, 2B]

        # Máscara: excluir diagonal (auto-similitud)
        mask_diag = torch.eye(2 * B, device=z.device).bool()
        sim = sim.masked_fill(mask_diag, float('-inf'))

        # Positivos: índices (i, i+B) y (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B,     device=z.device)
        ])  # [2B]

        loss = F.cross_entropy(sim, labels)
        return loss


# ══════════════════════════════════════════════════════════════════════════════
# 4. ENTRENAMIENTO DEL ENCODER
# ══════════════════════════════════════════════════════════════════════════════

def train_histo_encoder(
    data_dir: str,
    encoder_out: str,
    crop_size:   int   = 224,
    batch_size:  int   = 64,
    max_epochs:  int   = 50,
    lr:          float = 3e-4,
    temperature: float = 0.1,
    device: str = "cuda",
):
    """
    Entrena el encoder H&E con SimCLR sobre pares Z-adyacentes.
    Guarda log en <encoder_out>.log con cada epoch, loss y lr.

    Tiempo estimado:
        - 10,000 slices x 50 epochs en A100: ~45-60 min
        - En GPU consumer (RTX 3090): ~2-3h
        - batch_size=64 requiere ~8GB VRAM — bajar a 32 si hay OOM
    """
    out_path = Path(encoder_out)
    log_path = out_path.with_suffix(".log")
    logger   = setup_logger(log_path)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"=== SimCLR H&E Encoder Training ===")
    logger.info(f"Inicio:      {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Device:      {dev}")
    logger.info(f"Data dir:    {data_dir}")
    logger.info(f"Encoder out: {out_path}")
    logger.info(f"Log file:    {log_path}")
    logger.info(f"Batch size:  {batch_size} | Epochs: {max_epochs} | LR: {lr} | Tau: {temperature}")
    logger.info(f"{'─'*60}")

    dataset = AdjacentSlicePairDataset(data_dir, crop_size=crop_size)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=4, pin_memory=True, drop_last=True)
    logger.info(f"Pares adyacentes: {len(dataset):,} | Batches/epoch: {len(loader)}")
    logger.info(f"{'─'*60}")

    encoder   = HistoEncoder(pretrained_imagenet=False).to(dev)
    criterion = NTXentLoss(temperature=temperature)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=lr * 0.01
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss    = float('inf')
    history      = []   # lista de dicts por epoch para resumen final

    for epoch in range(max_epochs):
        encoder.train()
        losses = []

        for batch_idx, (view_a, view_b) in enumerate(tqdm(
                loader, desc=f"Epoch {epoch+1}/{max_epochs}", leave=False)):
            view_a = view_a.to(dev)
            view_b = view_b.to(dev)

            z_a = encoder(view_a)
            z_b = encoder(view_b)

            loss = criterion(z_a, z_b)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

            # Print cada 10 batches para mantener sesion activa en cloud
            if (batch_idx + 1) % 10 == 0:
                print(f"  batch {batch_idx+1}/{len(loader)} | "
                      f"loss={loss.item():.4f}", flush=True)

        scheduler.step()
        avg_loss = float(np.mean(losses))
        lr_now   = scheduler.get_last_lr()[0]

        # Interpretación del loss para el log
        if avg_loss < 2.0:
            quality = "EXCELENTE"
        elif avg_loss < 3.0:
            quality = "BUENO"
        elif avg_loss < 4.0:
            quality = "PROGRESANDO"
        else:
            quality = "INICIO"

        saved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "encoder_state": {
                    k: v for k, v in encoder.state_dict().items()
                    if not k.startswith("projector")
                },
                "epoch":    epoch,
                "loss":     best_loss,
                "config": {
                    "crop_size":   crop_size,
                    "batch_size":  batch_size,
                    "lr":          lr,
                    "temperature": temperature,
                    "max_epochs":  max_epochs,
                }
            }, out_path)
            saved = " ← checkpoint guardado"

        log_line = (f"Epoch {epoch+1:3d}/{max_epochs} | "
                    f"loss={avg_loss:.4f} | "
                    f"lr={lr_now:.2e} | "
                    f"[{quality}]{saved}")
        logger.info(log_line)

        history.append({
            "epoch":    epoch + 1,
            "loss":     avg_loss,
            "lr":       lr_now,
            "quality":  quality,
            "saved":    bool(saved),
        })

    # Resumen final en el log
    logger.info(f"{'─'*60}")
    logger.info(f"ENTRENAMIENTO COMPLETADO")
    logger.info(f"Fin:           {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Mejor loss:    {best_loss:.4f}")
    logger.info(f"Encoder:       {out_path}")
    logger.info(f"Log guardado:  {log_path}")

    # Curva de convergencia resumida (cada 10 epochs)
    logger.info(f"{'─'*60}")
    logger.info("Curva de convergencia:")
    for h in history[::max(1, max_epochs//10)]:
        bar = "█" * int(max(0, 5.0 - h["loss"]) * 4)
        logger.info(f"  Epoch {h['epoch']:3d} | loss={h['loss']:.4f} | {bar}")

    if best_loss < 2.0:
        logger.info("RESULTADO: Excelente — encoder listo para uso en HistoPerceptualLoss")
    elif best_loss < 3.0:
        logger.info("RESULTADO: Bueno — encoder util, considerar mas epochs si hay tiempo")
    else:
        logger.info("RESULTADO: Suboptimo — considerar aumentar max_epochs o bajar temperatura")


# ══════════════════════════════════════════════════════════════════════════════
# 5. PÉRDIDA PERCEPTUAL HISTOLÓGICA
# ══════════════════════════════════════════════════════════════════════════════

class HistoPerceptualLoss(nn.Module):
    """
    Pérdida perceptual usando el encoder H&E entrenado con SimCLR.

    Interfaz idéntica a la PerceptualLoss original — drop-in replacement.

    Extrae features de dos capas intermedias del encoder:
        layer2 (128ch) → texturas finas: núcleos, membrana basal
        layer3 (256ch) → estructuras medias: lúmenes, patrón glandular

    Comparado con VGG genérico:
        - VGG layer relu2_2: optimizado para bordes de objetos naturales
        - HistoEncoder layer2: optimizado para bordes de estructuras H&E
        La diferencia práctica: HistoEncoder penaliza más fuertemente la
        borrosidad de bordes glandulares que VGG, que puede ignorarlos
        si el color global es correcto.

    Parámetros:
        checkpoint_path: path al .pt generado por train_histo_encoder()
        w_fine:   peso de features layer2 (texturas finas)
        w_medium: peso de features layer3 (estructuras medias)
        Suma de pesos = 1.0 por convención, aunque no es obligatorio.
    """

    def __init__(
        self,
        checkpoint_path: str,
        w_fine:   float = 0.4,
        w_medium: float = 0.6,
    ):
        super().__init__()
        self.w_fine   = w_fine
        self.w_medium = w_medium

        # Cargar encoder sin projection head
        encoder = HistoEncoder(pretrained_imagenet=False)
        ckpt    = torch.load(checkpoint_path, map_location="cpu")
        missing, unexpected = encoder.load_state_dict(
            ckpt["encoder_state"], strict=False
        )
        # missing esperados: projector.* — son los pesos que descartamos
        non_projector_missing = [k for k in missing if "projector" not in k]
        if non_projector_missing:
            print(f"[HistoPerceptualLoss] WARNING: keys missing: {non_projector_missing}")

        # Guardar solo las partes que usaremos
        self.stem   = encoder.stem.eval()
        self.layer1 = encoder.layer1.eval()
        self.layer2 = encoder.layer2.eval()
        self.layer3 = encoder.layer3.eval()

        # Congelar — esta red no se entrena
        for p in self.parameters():
            p.requires_grad = False

        # Normalización para el encoder (entrenado con [-1,1] → convertir a [0,1])
        self.register_buffer(
            "mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer(
            "std",  torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

        print(f"[HistoPerceptualLoss] Cargado desde: {checkpoint_path}")
        print(f"  epoch={ckpt.get('epoch', '?')} | loss={ckpt.get('loss', '?'):.4f}")

    def _extract(self, x: torch.Tensor):
        """[-1,1] → features (f2, f3) en float32."""
        x = x.float()
        # El encoder fue entrenado con imgs en [-1,1] ya que usamos
        # transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return f2, f3

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   imagen reconstruida en [-1,1]  [B,3,H,W]
            target: imagen original en [-1,1]       [B,3,H,W]
        Returns:
            loss escalar (L1 en espacio de features)
        """
        pred_f2,   pred_f3   = self._extract(pred)
        target_f2, target_f3 = self._extract(target)

        loss = (self.w_fine   * F.l1_loss(pred_f2, target_f2) +
                self.w_medium * F.l1_loss(pred_f3, target_f3))
        return loss


# ══════════════════════════════════════════════════════════════════════════════
# 6. CÓMO INTEGRAR EN TUS SCRIPTS EXISTENTES
# ══════════════════════════════════════════════════════════════════════════════

"""
A. En finetune_vae_histology.py
───────────────────────────────
Reemplaza la línea:
    perceptual_loss_fn = PerceptualLoss().to(device)

Por:
    from histo_perceptual_loss import HistoPerceptualLoss
    perceptual_loss_fn = HistoPerceptualLoss(
        "./checkpoints/histo_encoder.pt"
    ).to(device)

El resto del código del VAE no cambia — la interfaz es idéntica.


B. En train_interpolation_diffusion.py
───────────────────────────────────────
Añadir pérdida perceptual al loss de interpolación existente:

    from histo_perceptual_loss import HistoPerceptualLoss

    # En __init__ o setup:
    self.histo_perceptual = HistoPerceptualLoss(
        args.histo_encoder_ckpt
    ).to(device)

    # En _interpolation_diffusion_loss, después de calcular eps_pred:
    # Decodificar predicción para calcular pérdida perceptual en imagen
    with torch.no_grad():
        z_pred = scheduler.step(eps_pred, t, z_mid_t).pred_original_sample
        img_pred   = vae.decode(z_pred / vae.config.scaling_factor).sample
        img_mid_gt = vae.decode(z_mid_gt / vae.config.scaling_factor).sample

    loss_perceptual = self.histo_perceptual(img_pred, img_mid_gt)

    # Loss final ponderada:
    loss = loss_diffusion + 0.1 * loss_perceptual
    # Nota: peso 0.1 porque loss_diffusion ya está en escala de ruido
    # Ajustar según magnitudes relativas observadas en entrenamiento
"""


# ══════════════════════════════════════════════════════════════════════════════
# 7. ARGPARSE Y MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Entrenar encoder perceptual H&E con SimCLR")

    default_data_dir = os.environ.get(
        "HISTO_DATA_DIR",
        "/teamspace/lightning_storage/dataset/HE False-Colorized XY",
    )
    default_encoder_out = os.environ.get(
        "HISTO_ENCODER_CKPT",
        "./checkpoints/histo_encoder.pt",
    )

    p.add_argument("--data_dir", type=str,
                   default=default_data_dir)
    p.add_argument("--encoder_out", type=str,
                   default=default_encoder_out)
    p.add_argument("--crop_size",   type=int,   default=224)
    p.add_argument("--batch_size",  type=int,   default=64,
                   help="Bajar a 32 si hay OOM en GPU consumer")
    p.add_argument("--max_epochs",  type=int,   default=50)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--device",      type=str,   default="cuda")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    train_histo_encoder(
        data_dir     = args.data_dir,
        encoder_out  = args.encoder_out,
        crop_size    = args.crop_size,
        batch_size   = args.batch_size,
        max_epochs   = args.max_epochs,
        lr           = args.lr,
        temperature  = args.temperature,
        device       = args.device,
    )