"""
Custom callbacks for automatic checkpoint backup to Kaggle output directory.
"""
import os
import shutil
from pathlib import Path
from lightning.pytorch.callbacks import Callback


class KaggleCheckpointBackup(Callback):
    """
    Automatically copies checkpoints to /kaggle/working/output after each save.
    This ensures your progress is saved even if Kaggle terminates the session.
    """
    
    def __init__(self, output_dir="/kaggle/working/output"):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ KaggleCheckpointBackup initialized. Saving to: {self.output_dir}")
    
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        """Called when a checkpoint is saved by ModelCheckpoint callback."""
        # Get the checkpoint directory
        if trainer.checkpoint_callback is not None:
            ckpt_dir = Path(trainer.checkpoint_callback.dirpath)
            
            # Mirror only one latest checkpoint in output to avoid disk bloat.
            output_ckpt_dir = self.output_dir / "lightning_logs" / ckpt_dir.parent.parent.name / ckpt_dir.parent.name / "checkpoints"
            output_ckpt_dir.mkdir(parents=True, exist_ok=True)

            ckpt_files = list(ckpt_dir.glob("*.ckpt"))
            if not ckpt_files:
                return

            latest_ckpt = max(ckpt_files, key=lambda p: p.stat().st_mtime)

            # Keep only the latest file in output directory.
            for old_backup in output_ckpt_dir.glob("*.ckpt"):
                if old_backup.name != latest_ckpt.name:
                    old_backup.unlink(missing_ok=True)

            dest = output_ckpt_dir / latest_ckpt.name
            shutil.copy2(latest_ckpt, dest)
            size_mb = latest_ckpt.stat().st_size / (1024 * 1024)
            print(f"💾 Synced latest checkpoint: {latest_ckpt.name} ({size_mb:.1f} MB) -> {dest}")
    
    def on_train_end(self, trainer, pl_module):
        """No-op at train end to avoid copying full lightning_logs and duplicating storage."""
        print("\n🎉 Training ended. Backup callback kept only latest checkpoint in output.")
