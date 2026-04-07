# -------------------------------------------------------
# MANUAL SETUP REQUIRED BEFORE RUNNING:
# 1. git clone https://github.com/princeton-vl/RAFT.git
# 2. cd RAFT && pip install -e . && cd ..
# 3. cd RAFT && bash scripts/download_models.sh && cd ..
# 4. Verify ./RAFT/models/raft-small.pth EXISTS.
#    DO NOT use raft-sintel.pth — wrong architecture.
# 5. If RAFT is not installed, pass --raft_core_dir to training/inference.
# -------------------------------------------------------
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_raft_components(raft_core_dir=None):
    """Import RAFT modules, optionally adding a custom core directory to sys.path."""
    try:
        from raft import RAFT  # type: ignore
        from utils.utils import InputPadder  # type: ignore
        return RAFT, InputPadder
    except ModuleNotFoundError:
        default_core = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "RAFT", "core")
        )
        candidate_core = raft_core_dir or default_core
        candidate_core = os.path.abspath(candidate_core)

        if candidate_core not in sys.path:
            sys.path.insert(0, candidate_core)

        try:
            from raft import RAFT  # type: ignore
            from utils.utils import InputPadder  # type: ignore
            return RAFT, InputPadder
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "No se pudo importar RAFT. Instala RAFT con `pip install -e` o "
                "pasa un directorio valido con --raft_core_dir (debe apuntar a RAFT/core). "
                f"Valor recibido: {candidate_core}"
            ) from exc


class RAFTLiteHistology(nn.Module):
    def __init__(
        self,
        raft_weights_path="./RAFT/models/raft-small.pth",
        raft_core_dir=None,
        iters_train=12,
        iters_infer=6,
    ):
        super().__init__()
        RAFT, InputPadder = _import_raft_components(raft_core_dir)

        class Args:
            small = True
            mixed_precision = True
            alternate_corr = False
            dropout = 0.0

            def __contains__(self, item):
                # RAFT checks options via syntax like: 'dropout' in args.
                return hasattr(self, item)

        self.model = RAFT(Args())

        if not os.path.exists(raft_weights_path):
            raise FileNotFoundError(
                f"No se encontraron pesos de RAFT en: {raft_weights_path}. "
                "Pasa --raft_weights con una ruta valida."
            )

        state = torch.load(raft_weights_path, map_location="cpu")
        new_state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(new_state, strict=True)

        self.iters_train = iters_train
        self.iters_infer = iters_infer
        self._InputPadder = InputPadder

    def forward(self, img1, img2, training=True):
        img1_ = (img1 + 1.0) * 127.5
        img2_ = (img2 + 1.0) * 127.5

        padder = self._InputPadder(img1_.shape)
        img1_p, img2_p = padder.pad(img1_, img2_)

        iters = self.iters_train if training else self.iters_infer

        if training:
            # RAFT train-mode often returns a list of flow predictions.
            out = self.model(img1_p, img2_p, iters=iters, test_mode=False)
            if isinstance(out, (list, tuple)):
                # If this is a list of multi-iteration flows, use the final refined flow.
                if len(out) > 0 and isinstance(out[0], torch.Tensor):
                    flow_up = out[-1]
                else:
                    # Some forks may still return (flow_low, flow_up) in train mode.
                    flow_up = out[-1]
            else:
                flow_up = out
        else:
            out = self.model(img1_p, img2_p, iters=iters, test_mode=True)
            # Standard RAFT test-mode returns (flow_low, flow_up).
            if isinstance(out, (list, tuple)):
                flow_up = out[-1]
            else:
                flow_up = out

        if isinstance(flow_up, (list, tuple)):
            flow_up = flow_up[-1]

        flow = padder.unpad(flow_up)
        return flow


def get_raft_finetuning_loss(flow, src, tgt):
    """Warp src with flow and compute L1 to target."""
    b, _, h, w = src.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=flow.device),
        torch.arange(w, dtype=torch.float32, device=flow.device),
        indexing="ij",
    )
    grid = torch.stack([grid_x, grid_y], dim=0)
    grid = grid.unsqueeze(0).expand(b, -1, -1, -1)

    grid_new = grid + flow
    grid_new[:, 0] = 2.0 * grid_new[:, 0] / (w - 1) - 1.0
    grid_new[:, 1] = 2.0 * grid_new[:, 1] / (h - 1) - 1.0
    grid_new = grid_new.permute(0, 2, 3, 1)

    warped = F.grid_sample(
        src,
        grid_new,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    return F.l1_loss(warped, tgt)
