import argparse
import csv
import os
import re
import shutil
import errno
from pathlib import Path
from typing import Iterable, List, Tuple


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract_slice_id(path: Path) -> int | None:
    """Extract first numeric token from filename stem."""
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else None


def list_images(root: Path) -> List[Tuple[int, Path]]:
    """Return sorted (slice_id, path) pairs for all supported image files."""
    items: List[Tuple[int, Path]] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        sid = extract_slice_id(p)
        if sid is None:
            continue
        items.append((sid, p))

    if not items:
        raise RuntimeError(
            f"No image files with numeric IDs found under: {root}\n"
            "Expected names like: 0001.tiff or slice_00500_HE_full.tif"
        )

    items.sort(key=lambda x: (x[0], x[1].name))

    seen = {}
    duplicates = []
    for sid, p in items:
        if sid in seen:
            duplicates.append((sid, seen[sid], p))
        else:
            seen[sid] = p

    if duplicates:
        lines = [f"slice_id={sid}: {a} | {b}" for sid, a, b in duplicates[:10]]
        raise RuntimeError(
            "Duplicate slice IDs detected. Fix names before splitting.\n"
            + "\n".join(lines)
        )

    return items


def ensure_clean_dir(path: Path, clear: bool) -> None:
    if path.exists() and clear:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    if mode == "copy":
        shutil.copy2(src, dst)
        return

    if mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError as e:
            # Some cloud filesystems (FUSE/NFS/object layers) do not support hardlinks.
            if e.errno in {errno.ENOSYS, errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTSUP}:
                print(f"[warn] hardlink no soportado, copiando archivo: {src.name}")
                shutil.copy2(src, dst)
            else:
                raise
        return

    if mode == "symlink":
        try:
            os.symlink(src, dst)
        except OSError as e:
            if e.errno in {errno.ENOSYS, errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}:
                print(f"[warn] symlink no soportado, copiando archivo: {src.name}")
                shutil.copy2(src, dst)
            else:
                raise
        return

    raise ValueError(f"Unsupported mode: {mode}")


def split_items(
    items: List[Tuple[int, Path]],
    val_ratio: float,
    min_val: int,
) -> Tuple[List[Tuple[int, Path]], List[Tuple[int, Path]]]:
    n_total = len(items)
    n_val = max(min_val, int(round(n_total * val_ratio)))
    n_val = min(max(1, n_val), n_total - 1)

    # Chronological split: early slices for train, final slices for val.
    train = items[: n_total - n_val]
    val = items[n_total - n_val :]
    return train, val


def write_manifest(manifest_path: Path, rows: Iterable[Tuple[str, int, Path]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "slice_id", "source_path"])
        for split, sid, src in rows:
            writer.writerow([split, sid, str(src)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare train/val folders from a single slice directory for interpolation training."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=os.environ.get("HISTO_DATA_DIR"),
        help="Directory containing all slice images (e.g., /teamspace/.../HE False-Colorized XY).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=os.environ.get("HISTO_SPLIT_ROOT", "./prepared_interpolation_data"),
        help="Output root directory where train/ and val/ folders are created.",
    )
    parser.add_argument(
        "--train_name",
        type=str,
        default="train",
        help="Name for train split folder under output_root.",
    )
    parser.add_argument(
        "--val_name",
        type=str,
        default="val",
        help="Name for val split folder under output_root.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.10,
        help="Validation ratio from tail of ordered slices (default: 0.10).",
    )
    parser.add_argument(
        "--min_val",
        type=int,
        default=200,
        help="Minimum number of validation slices.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["hardlink", "symlink", "copy"],
        default="hardlink",
        help="How to materialize files in split folders.",
    )
    parser.add_argument(
        "--clear_output",
        action="store_true",
        help="Delete output split folders before writing.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print what would be done; do not create files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    train_dir = output_root / args.train_name
    val_dir = output_root / args.val_name
    manifest_path = output_root / "split_manifest.csv"

    if not args.input_dir:
        raise ValueError(
            "Missing --input_dir. Provide --input_dir or set HISTO_DATA_DIR."
        )

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")

    items = list_images(input_dir)
    train_items, val_items = split_items(items, val_ratio=args.val_ratio, min_val=args.min_val)

    print(f"[info] input slices: {len(items)}")
    print(f"[info] train slices: {len(train_items)}")
    print(f"[info] val slices:   {len(val_items)}")
    print(f"[info] mode: {args.mode} | dry_run={args.dry_run}")

    if train_items:
        print(f"[info] train id range: {train_items[0][0]}..{train_items[-1][0]}")
    if val_items:
        print(f"[info] val id range:   {val_items[0][0]}..{val_items[-1][0]}")

    rows = []
    rows.extend(("train", sid, src) for sid, src in train_items)
    rows.extend(("val", sid, src) for sid, src in val_items)

    if args.dry_run:
        print("[dry-run] No files created.")
        return

    ensure_clean_dir(train_dir, clear=args.clear_output)
    ensure_clean_dir(val_dir, clear=args.clear_output)

    for sid, src in train_items:
        dst = train_dir / src.name
        link_or_copy(src, dst, mode=args.mode)

    for sid, src in val_items:
        dst = val_dir / src.name
        link_or_copy(src, dst, mode=args.mode)

    write_manifest(manifest_path, rows)

    print(f"[done] train folder: {train_dir}")
    print(f"[done] val folder:   {val_dir}")
    print(f"[done] manifest:     {manifest_path}")


if __name__ == "__main__":
    main()
