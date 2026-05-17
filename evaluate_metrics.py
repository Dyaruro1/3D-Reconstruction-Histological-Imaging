import os
import glob
import json
import argparse
import numpy as np
from PIL import Image

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
except ImportError:
    print("Error: Falta la librería scikit-image.")
    print("Por favor instálala ejecutando: pip install scikit-image")
    exit(1)

def calculate_metrics(img_true_path, img_pred_path):
    """
    Calcula PSNR, RMSE, SSIM y MAE dadas las rutas de la imagen real y la predicción.
    """
    img_true = np.array(Image.open(img_true_path).convert('RGB'), dtype=np.float32)
    img_pred = np.array(Image.open(img_pred_path).convert('RGB'), dtype=np.float32)

    # Asegurarnos de que las dimensiones coinciden (por si hubo un ligero recorte)
    if img_true.shape != img_pred.shape:
        h = min(img_true.shape[0], img_pred.shape[0])
        w = min(img_true.shape[1], img_pred.shape[1])
        img_true = img_true[:h, :w, :]
        img_pred = img_pred[:h, :w, :]

    # MAE (Mean Absolute Error)
    mae = np.mean(np.abs(img_true - img_pred))
    
    # MSE y RMSE
    mse = np.mean((img_true - img_pred) ** 2)
    rmse = np.sqrt(mse)
    
    # PSNR (Peak Signal-to-Noise Ratio)
    # Rango de color es de 0 a 255.
    p_val = psnr(img_true, img_pred, data_range=255.0)
    
    # SSIM (Structural Similarity Index)
    s_val = ssim(img_true, img_pred, data_range=255.0, channel_axis=-1)
    
    return p_val, rmse, s_val, mae

def evaluate_all_steps(gt_dir, preds_base_dir, steps_list, output_json):
    """
    Recorre por cada step, evalúa las predicciones frente al Ground Truth y saca medias.
    """
    results = {}
    
    for step in steps_list:
        print(f"\n[*] Evaluando Step {step}...")
        
        # Asumimos que las predicciones de cada step están en subcarpetas
        # Ej. preds_base_dir/step_3/ o preds_base_dir/3/
        step_dir = os.path.join(preds_base_dir, f"step_{step}")
        if not os.path.exists(step_dir):
            step_dir = os.path.join(preds_base_dir, str(step)) # Intento 2 sin el prefijo 'step_'
        
        if not os.path.exists(step_dir):
            print(f"    [!] No se encontró carpeta para el step {step}. (Buscado en: {step_dir})")
            continue
            
        pred_files = glob.glob(os.path.join(step_dir, "*.*"))
        valid_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        pred_files = [f for f in pred_files if os.path.splitext(f)[1].lower() in valid_extensions]
        
        if not pred_files:
            print(f"    [!] No se encontraron imágenes en la carpeta del step {step}.")
            continue

        step_psnr = []
        step_rmse = []
        step_ssim = []
        step_mae = []

        for pred_path in pred_files:
            filename = os.path.basename(pred_path)
            gt_path = os.path.join(gt_dir, filename)
            
            if not os.path.exists(gt_path):
                print(f"    [!] Advertencia: No se halló el original para {filename} en GT.")
                continue
                
            p_val, rmse, s_val, mae = calculate_metrics(gt_path, pred_path)
            
            step_psnr.append(p_val)
            step_rmse.append(rmse)
            step_ssim.append(s_val)
            step_mae.append(mae)
            
        if step_psnr:
            results[f"step_{step}"] = {
                "PSNR": float(np.mean(step_psnr)),
                "RMSE": float(np.mean(step_rmse)),
                "SSIM": float(np.mean(step_ssim)),
                "MAE":  float(np.mean(step_mae)),
                "archivos_evaluados": len(step_psnr)
            }
            print(f"    -> Promedio Step {step} - Archivos: {len(step_psnr)}")
            print(f"       PSNR: {results[f'step_{step}']['PSNR']:.4f}")
            print(f"       RMSE: {results[f'step_{step}']['RMSE']:.4f}")
            print(f"       SSIM: {results[f'step_{step}']['SSIM']:.4f}")
            print(f"       MAE:  {results[f'step_{step}']['MAE']:.4f}")
        else:
            print(f"    [!] No se pudieron evaluar imágenes para el step {step}.")

    # Guardar resumen final en reporte
    if results:
        with open(output_json, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"\n[*] Métricas guardadas exitosamente en: {output_json}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcular Métricas de Cortes Histológicos por Step Sizes")
    parser.add_argument("--gt", type=str, required=True, help="Carpeta de Ground Truth (ej. /kaggle/input/...)")
    parser.add_argument("--preds", type=str, required=True, help="Carpeta base con las predicciones agrupadas por carpetas de steps (ej. step_3, step_5)")
    parser.add_argument("--out", type=str, default="resumen_metricas.json", help="Nombre del archivo JSON u output")
    
    args = parser.parse_args()
    
    steps_disponibles = [3, 5, 7, 11, 21, 35, 51]
    
    evaluate_all_steps(args.gt, args.preds, steps_disponibles, args.out)