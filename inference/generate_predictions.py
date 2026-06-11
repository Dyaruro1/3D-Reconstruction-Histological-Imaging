import os
import glob
import argparse
import torch
from tqdm import tqdm

from src.lightning_module import HEInterpolationModule
from src.utils import extract_index
from inference.inference import pad_to_multiple, crop_to_original, load_image, save_image

def generate_predictions(img_dir, ckpt_path, out_base_dir, step, device='cuda'):
    """
    Genera predicciones por lotes para un 'step size' específico.
    Según tu lógica: Si step=3, el gap será 4. Toma los índices [0, 4] y predice [2].
    Luego [4, 8] y predice [6], y así sucesivamente, para ahorrar espacio.
    """
    print(f"[*] Cargando modelo desde: {ckpt_path}")
    model = HEInterpolationModule.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    model.freeze()
    model.to(device)

    # Cargar y ordenar todas las imagenes
    valid_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    all_files = glob.glob(os.path.join(img_dir, "*.*"))
    all_files = [f for f in all_files if os.path.splitext(f)[1].lower() in valid_extensions]

    # Ordenar por indice numerico de slice para evitar orden lexicografico
    files_with_idx = []
    bad_files = []
    for f in all_files:
        idx = extract_index(os.path.basename(f))
        if idx < 0:
            bad_files.append(f)
        else:
            files_with_idx.append((idx, f))

    if bad_files:
        print(f"[!] Se ignoraron {len(bad_files)} archivos sin indice de slice valido.")

    files_with_idx.sort(key=lambda x: x[0])
    all_files = [f for _, f in files_with_idx]
    
    if not all_files:
        print(f"[!] No se encontraron imágenes válidas en {img_dir}")
        return

    print(f"[*] Total de imágenes encontradas en secuencia: {len(all_files)}")

    print(f"\n[{'-'*10} Procesando Step Size: {step} {'-'*10}]")
    step_out_dir = os.path.join(out_base_dir, f"step_{step}")
    os.makedirs(step_out_dir, exist_ok=True)

    # Lógica de distanciamiento
    # Si ingresas --step 3, el hueco físico entre la A y la B es de 4. (0 y 4)
    gap = step + 1
    half_gap = gap // 2

    count = 0
    # Iterar saltando de 'gap' en 'gap' (ej: 0, 4, 8, 12)
    for i in tqdm(range(0, len(all_files) - gap, gap), desc=f"Inferencia Step {step}"):
        path_a = all_files[i]
        path_b = all_files[i + gap]
        path_target = all_files[i + half_gap] # Nombre de la imagen exacta en el medio
        
        filename = os.path.basename(path_target)
        out_path = os.path.join(step_out_dir, filename)

        # Si ya se generó, la podemos saltar
        if os.path.exists(out_path):
            continue

        # --- Proceso de Inferencia ---
        img_a = load_image(path_a)
        img_b = load_image(path_b)
        
        original_shape = (img_a.shape[1], img_a.shape[2])
        
        img_a_padded, _ = pad_to_multiple(img_a, multiple=16)
        img_b_padded, _ = pad_to_multiple(img_b, multiple=16)
        
        img_a_tensor = img_a_padded.unsqueeze(0).to(device)
        img_b_tensor = img_b_padded.unsqueeze(0).to(device)

        with torch.no_grad():
            out_tensor = model(img_a_tensor, img_b_tensor)
        
        out_tensor = out_tensor.squeeze(0).cpu()
        out_cropped = crop_to_original(out_tensor, original_shape)
        
        save_image(out_cropped, out_path)
        count += 1
        
    print(f"[*] Step {step} completado. Nuevas predicciones generadas: {count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generación manual de predicción por step iterativo")
    parser.add_argument("--img_dir", type=str, required=True, help="Ruta a la carpeta con todas las imágenes originales")
    parser.add_argument("--ckpt", type=str, required=True, help="Ruta al checkpoint del modelo (.ckpt)")
    parser.add_argument("--out_base", type=str, required=True, help="Carpeta base donde se guardará la salida (ej: ./predicciones)")
    parser.add_argument("--step", type=int, required=True, help="Tamaño del step a procesar (ej: 3)")
    parser.add_argument("--cpu", action="store_true", help="Forzar uso de CPU")
    
    args = parser.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    
    generate_predictions(args.img_dir, args.ckpt, args.out_base, args.step, device)