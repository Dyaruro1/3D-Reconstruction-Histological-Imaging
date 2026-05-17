import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from src.lightning_module import HEInterpolationModule

def pad_to_multiple(img_tensor, multiple=16):
    """
    Rellena (pad) un tensor de imagen (C, H, W) para que sus dimensiones espaciales
    sean múltiplos del valor dado. Usamos 'reflect' para evitar bordes negros.
    Retorna el tensor rellenado y las dimensiones originales para luego recortar.
    """
    _, h, w = img_tensor.shape
    
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    
    # El padding en PyTorch asume formato (padding_left, padding_right, padding_top, padding_bottom)
    # Rellenamos sólo a la derecha y abajo
    padding = (0, pad_w, 0, pad_h)
    
    # Usamos reflect pad que es mejor para imágenes histológicas
    img_padded = F.pad(img_tensor.unsqueeze(0), padding, mode='reflect').squeeze(0)
    
    return img_padded, (h, w)

def crop_to_original(img_padded, original_shape):
    """
    Recorta el tensor de vuelta a las dimensiones originales.
    """
    h, w = original_shape
    return img_padded[:, :h, :w]

def load_image(path):
    """
    Carga la imagen, la convierte a float32 entre 0 y 1, y la transforma a tensor (C, H, W).
    """
    img = Image.open(path).convert('RGB')
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def save_image(tensor, path):
    """
    Guarda el tensor (C, H, W) como imagen.
    """
    arr = tensor.permute(1, 2, 0).cpu().numpy()
    # Asegurar que esté entre 0 y 255
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img.save(path)

def infer(model_path, path_a, path_b, output_path, device='cuda'):
    """
    Ejecuta el modelo en modo inferencia, aplicando padding y recorte automático.
    """
    print(f"[*] Cargando modelo desde: {model_path}")
    
    # Cargar modelo desde el checkpoint
    model = HEInterpolationModule.load_from_checkpoint(model_path, map_location=device)
    model.eval()
    model.freeze()

    print(f"[*] Cargando imágenes de entrada...")
    img_a = load_image(path_a)
    img_b = load_image(path_b)
    
    # Original shape asume que img_a y img_b son del mismo tamaño
    original_shape = (img_a.shape[1], img_a.shape[2])
    print(f"[*] Tamaño original de entrada: {original_shape[0]}x{original_shape[1]}")

    # Rellenar al múltiplo de 16
    img_a_padded, _ = pad_to_multiple(img_a, multiple=16)
    img_b_padded, _ = pad_to_multiple(img_b, multiple=16)
    
    # Agregar dimensión del batch y enviar al dispositivo
    img_a_tensor = img_a_padded.unsqueeze(0).to(device)
    img_b_tensor = img_b_padded.unsqueeze(0).to(device)

    print(f"[*] Tamaño con padding (múltiplo de 16): {img_a_tensor.shape[2]}x{img_a_tensor.shape[3]}")

    # Inferencia
    print(f"[*] Ejecutando inferencia neuronal...")
    with torch.no_grad():
        out_tensor = model(img_a_tensor, img_b_tensor)
    
    # Quitar dimensión de batch y traer a CPU
    out_tensor = out_tensor.squeeze(0).cpu()

    # Recortar de vuelta al tamaño original
    out_cropped = crop_to_original(out_tensor, original_shape)
    
    # Guardar
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_image(out_cropped, output_path)
    print(f"[*] Éxito. Imagen reconstruida de tamaño {out_cropped.shape[1]}x{out_cropped.shape[2]} guardada en: {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Inferencia de Attention U-Net con padding automático")
    parser.add_argument("--ckpt", type=str, required=True, help="Ruta al archivo .ckpt (checkpoint del modelo)")
    parser.add_argument("--img_a", type=str, required=True, help="Ruta a la primera imagen (Corte A)")
    parser.add_argument("--img_b", type=str, required=True, help="Ruta a la segunda imagen (Corte B)")
    parser.add_argument("--out", type=str, default="resultado_interpolado.tif", help="Ruta de salida")
    parser.add_argument("--cpu", action="store_true", help="Forzar el uso de CPU (por defecto usa CUDA si está disponible)")
    
    args = parser.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    
    infer(args.ckpt, args.img_a, args.img_b, args.out, device=device)
