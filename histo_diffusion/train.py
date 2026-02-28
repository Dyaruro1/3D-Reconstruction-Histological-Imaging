import os
import glob
import argparse
import math
import torch
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from data import HistoSRDataModule
from model import HistoDiffusionModule
from callbacks import KaggleCheckpointBackup


def find_latest_checkpoint(logs_dir="lightning_logs"):
    """
    Automatically find the most recent checkpoint file.
    Returns None if no checkpoint is found.
    """
    ckpt_patterns = [
        f"{logs_dir}/**/checkpoints/last.ckpt",
        f"{logs_dir}/**/checkpoints/epoch*.ckpt",
    ]
    
    all_ckpts = []
    for pattern in ckpt_patterns:
        all_ckpts.extend(glob.glob(pattern, recursive=True))
    
    if not all_ckpts:
        return None
    
    # Return the most recently modified checkpoint
    latest = max(all_ckpts, key=os.path.getmtime)
    return latest


def is_full_training_checkpoint(ckpt_path):
    """Return True if checkpoint contains optimizer/scheduler state for exact training resume."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        return False
    optimizer_states = ckpt.get("optimizer_states", None)
    return isinstance(optimizer_states, list) and len(optimizer_states) > 0


def main():
    parser = argparse.ArgumentParser(
        description="HistoDiffusion Training Script - Automatically detects and resumes from checkpoints"
    )
    
    # Required arguments
    parser.add_argument("--dataset_root", type=str, required=True, 
                       help="Path to dataset directory (must have train/LR, train/HR, test/LR, test/HR)")
    parser.add_argument("--swinir_ckpt", type=str, required=True,
                       help="Path to pretrained SwinIR checkpoint (70000_G.pth)")
    
    # Model configuration
    parser.add_argument("--model_id", type=str, default="sd2-community/stable-diffusion-2-1",
                       help="Stable Diffusion 2.1 model ID from HuggingFace")
    
    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Batch size (use 1 for Kaggle to avoid OOM)")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    parser.add_argument("--max_steps", type=int, default=205000,
                       help="Maximum training steps (default: 205000 as per architecture spec)")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate for AdamW optimizer (default: 1e-4)")
    parser.add_argument("--precision", type=str, default="32",
                       help="Training precision: 16-mixed, 32, bf16-mixed (default: 32 for stability)")
    parser.add_argument("--gradient_clip_val", type=float, default=1.0,
                       help="Gradient clipping value to reduce exploding gradients")
    parser.add_argument("--gradient_clip_algorithm", type=str, default="norm",
                       help="Gradient clipping algorithm: norm or value")
        
    # Logging and checkpointing
    parser.add_argument("--log_every_n_steps", type=int, default=50,
                       help="Log metrics every N steps")
    parser.add_argument("--val_check_interval", type=int, default=2000,
                       help="Run validation every N steps")
    parser.add_argument("--val_images", type=int, default=None,
                       help="Limit validation to N images per validation run (default: all validation images)")
    parser.add_argument("--save_every_n_steps", type=int, default=10000,
                       help="Save checkpoint every N steps")
    parser.add_argument("--save_top_k", type=int, default=1,
                       help="Keep only top-k checkpoints to limit disk usage")
    parser.add_argument("--save_last", action="store_true", default=False,
                       help="Also keep an extra last.ckpt (disabled by default to save space)")
    parser.add_argument("--save_weights_only", action="store_true", default=True,
                       help="Save weights-only checkpoints (much smaller, but no full optimizer resume)")
    parser.add_argument("--no_save_weights_only", dest="save_weights_only", action="store_false",
                       help="Disable weights-only mode and save full training state")
    
    # Checkpoint management
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                       help="Specific checkpoint path to resume from (if None, auto-detects latest)")
    parser.add_argument("--auto_resume", action="store_true", default=False,
                       help="Automatically resume from latest checkpoint if found (default: False)")
    parser.add_argument("--no_auto_resume", dest="auto_resume", action="store_false",
                       help="Disable automatic checkpoint detection")
    
    # Kaggle-specific options
    parser.add_argument("--auto_backup", action="store_true", default=False,
                       help="Auto-backup checkpoints to /kaggle/working/output (default: False to avoid duplicates)")
    parser.add_argument("--no_auto_backup", dest="auto_backup", action="store_false",
                       help="Disable automatic checkpoint backup")
    
    args = parser.parse_args()
    
    # Auto-detect checkpoint if not manually specified
    checkpoint_path = args.resume_from_checkpoint
    
    if checkpoint_path is None and args.auto_resume:
        # Try to find the latest checkpoint automatically
        detected_ckpt = find_latest_checkpoint()
        if detected_ckpt:
            checkpoint_path = detected_ckpt
            print(f"✅ Auto-detected checkpoint: {checkpoint_path}")
            print(f"   Training will resume from this checkpoint.\n")
        else:
            print("🆕 No previous checkpoint found. Starting fresh training.\n")
    elif checkpoint_path:
        print(f"✅ Resuming from specified checkpoint: {checkpoint_path}\n")
    else:
        print("🆕 Auto-resume disabled. Starting fresh training.\n")

    # Initialize data module
    dm = HistoSRDataModule(
        root=args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    
    # Initialize model
    model = HistoDiffusionModule(
        model_id=args.model_id,
        swinir_ckpt=args.swinir_ckpt,
        lr=args.lr,
    )

    # If checkpoint is weights-only, load weights manually and start with fresh optimizer state.
    if checkpoint_path:
        if is_full_training_checkpoint(checkpoint_path):
            print("🔁 Full training checkpoint detected (model + optimizer state).")
        else:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict, strict=True)
            checkpoint_path = None
            print("⚠️ Weights-only checkpoint detected.")
            print("   Loaded model weights and will continue training with a fresh optimizer state.\n")

    # Setup callbacks
    ckpt = ModelCheckpoint(
        save_top_k=args.save_top_k,
        monitor="val/loss",
        mode="min",
        save_last=args.save_last,
        save_weights_only=args.save_weights_only,
        every_n_train_steps=args.save_every_n_steps,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    
    # Build callbacks list
    callbacks = [ckpt, lr_monitor]
    
    # Add auto-backup callback for Kaggle if enabled
    if args.auto_backup:
        backup_callback = KaggleCheckpointBackup()
        callbacks.append(backup_callback)
        print("💾 Auto-backup enabled - checkpoints will be copied to /kaggle/working/output automatically\n")
    
    # Setup loggers
    tb_logger = TensorBoardLogger(save_dir="lightning_logs", name="tb")
    csv_logger = CSVLogger(save_dir="lightning_logs", name="csv")
    
    # Print training configuration
    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Dataset:              {args.dataset_root}")
    print(f"SwinIR checkpoint:    {args.swinir_ckpt}")
    print(f"Model ID:             {args.model_id}")
    print(f"Batch size:           {args.batch_size}")
    print(f"Max steps:            {args.max_steps:,}")
    print(f"Learning rate:        {args.lr}")
    print(f"Precision:            {args.precision}")
    print(f"Gradient clip:        {args.gradient_clip_algorithm} @ {args.gradient_clip_val}")
    print(f"Save every N steps:   {args.save_every_n_steps}")
    print(f"Save top-k:           {args.save_top_k}")
    print(f"Save last.ckpt:       {'Enabled' if args.save_last else 'Disabled'}")
    print(f"Weights-only ckpt:    {'Enabled' if args.save_weights_only else 'Disabled'}")
    print(f"Val check interval:   {args.val_check_interval}")
    if args.val_images is not None:
        print(f"Validation images:    {args.val_images} (limited)")
    else:
        print("Validation images:    All")
    print(f"Resume from:          {checkpoint_path if checkpoint_path else 'None (fresh start)'}")
    print(f"Auto-backup:          {'Enabled' if args.auto_backup else 'Disabled'}")
    print("=" * 60)
    print()

    # Convert desired number of validation images to number of validation batches.
    # Lightning accepts int (fixed #batches) or float (fraction of full val epoch).
    limit_val_batches = 1.0
    if args.val_images is not None:
        if args.val_images <= 0:
            raise ValueError("--val_images must be > 0 when provided")
        limit_val_batches = max(1, math.ceil(args.val_images / args.batch_size))
    
    # Initialize trainer
    trainer = L.Trainer(
        max_steps=args.max_steps,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        gradient_clip_algorithm=args.gradient_clip_algorithm,
        callbacks=callbacks,
        logger=[tb_logger, csv_logger],
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
        limit_val_batches=limit_val_batches,
    )
    
    # Start training
    print("🚀 Starting training...")
    trainer.fit(model, datamodule=dm, ckpt_path=checkpoint_path)
    
    print("\n✅ Training completed!")
    if args.auto_backup:
        print("💾 Final checkpoints have been backed up to /kaggle/working/output")


if __name__ == "__main__":
    main()
    