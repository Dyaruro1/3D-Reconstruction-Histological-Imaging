import os
import glob
import argparse
import torch
from tqdm import tqdm

from src.lightning_module import HEInterpolationModule
from inference import pad_to_multiple, crop_to_original, load_image, save_image

def generate_predictions(img_dir, ckpt_path, out_base_dir, steps_list, device='cuda'):
    """
    Genera predicciones en batch para múltiples 'step sizes'.
    Asume que img_dir contiene la secuencia completa ordenada de cortes.
    Para un step S, toma el corte i y el corte i+S, y predice el corte intermedio i + S//2.
    """
    print(f"[*] Cargando modelo desde: {ckpt_path}")
    model = HEInterpolationModule.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    model.freeze()
    model.to(device)

    # Cargar y ordenar todas las imágenes
    valid_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    all_files = glob.glob(os.path.join(img_dir, "*.*"))
    all_files = [f for f in all_files if os.path.splitext(f)[1].lower() in valid_extensions]
    
    # Ordenar alfanuméricamente para asegurar secuencia correcta
    all_files.sort()
    
    if not all_files:
        print(f"[!] No se encontraron imágenes válidas en {img_dir}")
        return

    print(f"[*] Total de imágenes encontradas en secuencia: {len(all_files)}")

    for step in steps_list:
        print(f"\n[{'-'*10} Procesando Step Size: {step} {'-'*10}]")
        step_out_dir = os.path.join(out_base_dir, f"step_{step}")
        os.makedirs(step_out_dir, exist_ok=True)

        # Si el step es 3, gap de 3. i y i+3, el medio es i + 1.5 -> redondeado podría ser i+1 o i+2.
        # Generalmente, el target es i + step // 2.
        half_step = step // 2

        count = 0
        # Iterar sobre las imágenes dejando el 'step' de distancia
        for i in tqdm(range(len(all_files) - step), desc=f"Inferencia Step {step}"):
            path_a = all_files[i]
            path_b = all_files[i + step]
            path_target = all_files[i + half_step] # Nombre de la imagen original a replicar
            
            filename = os.path.basename(path_target)
            out_path = os.path.join(step_out_dir, filename)

            # Si ya se generó, la podemos saltar (útil si se interrumpe el script)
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
    parser = argparse.ArgumentParser(description="Generación masiva de predicciones por steps")
    parser.add_argument("--img_dir", type=str, required=True, help="Ruta a la carpeta con todas las imágenes originales consecutivas")
    parser.add_argument("--ckpt", type=str, required=True, help="Ruta al checkpoint del modelo (.ckpt)")
    parser.add_argument("--out_base", type=str, required=True, help="Carpeta base donde se crearán las subcarpetas step_3, step_5, etc.")
    parser.add_argument("--steps", type=int, nargs="+", default=[3, 5, 7, 11, 21, 35, 51], help="Lista de steps a procesar separados por espacio")
    parser.add_argument("--cpu", action="store_true", help="Forzar uso de CPU")
    
    args = parser.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    
    generate_predictions(args.img_dir, args.ckpt, args.out_base, args.steps, device)