import os
import re
from src.config import ROOT_DIR

def extract_index(filename):
    stem, _ = os.path.splitext(filename)
    if stem.isdigit():
        return int(stem)
    m = re.search(r'slice_(\d+)', filename)
    return int(m.group(1)) if m else -1

def get_slices_dir(paciente):
    """Retorna la ruta completa a H&E_Full_Slices de un paciente."""
    return os.path.join(ROOT_DIR, paciente, 'H&E_Stained_TilesB', 'H&E_Full_Slices')

def build_pairs_for_patient(slices_dir, steps):
    """
    Construye todos los pares (path_a, path_b, path_mid, step)
    para un paciente dado, usando todos los steps.
    """
    valid = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp')
    all_files = sorted(
        [f for f in os.listdir(slices_dir) if f.lower().endswith(valid)],
        key=lambda f: extract_index(f)
    )
    idx_to_file = {extract_index(f): f for f in all_files}
    sorted_indices = sorted(idx_to_file.keys())

    if not sorted_indices:
        return []

    idx_min = sorted_indices[0]
    idx_max = sorted_indices[-1]

    pairs = []
    for step in steps:
        paso  = step + 1
        mitad = paso // 2
        idx_a = idx_min
        while True:
            idx_b   = idx_a + paso
            idx_mid = idx_a + mitad
            if idx_b > idx_max:
                break
            if (idx_a   in idx_to_file and
                idx_b   in idx_to_file and
                idx_mid in idx_to_file):
                pairs.append((
                    os.path.join(slices_dir, idx_to_file[idx_a]),
                    os.path.join(slices_dir, idx_to_file[idx_b]),
                    os.path.join(slices_dir, idx_to_file[idx_mid]),
                    step
                ))
            idx_a += paso
    return pairs
