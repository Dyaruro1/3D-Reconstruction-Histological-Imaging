import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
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
    
    return mse, rmse, mae, p_val, s_val

def evaluate_single_step(gt_dir, preds_base_dir, step, output_base):
    """
    Evalúa las predicciones frente al Ground Truth para un único step.
    Genera un archivo CSV con las métricas raw para boxplots y otro CSV con las métricas generales descritas.
    """
    print(f"\n[*] Evaluando Step {step}...")
    
    step_dir = os.path.join(preds_base_dir, f"step_{step}")
    if not os.path.exists(step_dir):
        step_dir = os.path.join(preds_base_dir, str(step))
    
    if not os.path.exists(step_dir):
        print(f"    [!] No se encontró carpeta para el step {step}. (Buscado en: {step_dir})")
        return
        
    pred_files = glob.glob(os.path.join(step_dir, "*.*"))
    valid_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    pred_files = [f for f in pred_files if os.path.splitext(f)[1].lower() in valid_extensions]
    
    if not pred_files:
        print(f"    [!] No se encontraron imágenes en la carpeta del step {step}.")
        return

    metrics_list = []

    for pred_path in pred_files:
        filename = os.path.basename(pred_path)
        gt_path = os.path.join(gt_dir, filename)
        
        if not os.path.exists(gt_path):
            print(f"    [!] Advertencia: No se halló el original para {filename} en GT.")
            continue
            
        mse, rmse, mae, p_val, s_val = calculate_metrics(gt_path, pred_path)
        
        metrics_list.append({
            "filename": filename,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "psnr": p_val,
            "ssim": s_val
        })
        
    if metrics_list:
        df = pd.DataFrame(metrics_list)
        
        # Archivos de salida
        raw_csv_path = f"{output_base}_step{step}_raw.csv"
        summary_csv_path = f"{output_base}_step{step}_summary.csv"
        
        # Guardar las métricas puras individuales (Ideal para Boxplots)
        df.to_csv(raw_csv_path, index=False)
        
        # Calcular el 'describe()' idéntico a tu tabla y guardarlo
        df_summary = df[["mse", "rmse", "mae", "psnr", "ssim"]].describe()
        df_summary.to_csv(summary_csv_path)
        
        print(f"    -> Step {step} completado - Archivos evaluados: {len(metrics_list)}")
        print(f"       [+] Raw Data (para boxplots) guardada en: {raw_csv_path}")
        print(f"       [+] Summary Data (min, std, mean, max...) guardada en: {summary_csv_path}")
        
    else:
        print(f"    [!] No se pudieron evaluar imágenes para el step {step}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcular Métricas de Cortes Histológicos para un Step en particular")
    parser.add_argument("--gt", type=str, required=True, help="Carpeta de Ground Truth (ej. /kaggle/input/...)")
    parser.add_argument("--preds", type=str, required=True, help="Carpeta base con las predicciones agrupadas por carpetas de steps")
    parser.add_argument("--step", type=int, required=True, help="El step size numérico a evaluar (ej. 3)")
    parser.add_argument("--out_base", type=str, default="metricas", help="Prefijo del nombre de los archivos CSV de salida")
    
    args = parser.parse_args()
    
    evaluate_single_step(args.gt, args.preds, args.step, args.out_base)