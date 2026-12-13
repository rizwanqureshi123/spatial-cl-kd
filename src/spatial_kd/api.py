"""High-level public inference API for SpatialCL-KD (encoding .h5ad slides & zero-shot marker imputation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker, is_artifact_marker
from spatial_kd.engine.trainer import resolve_device
from spatial_kd.single_cell.model import SpatialCLKDModel


class SpatialCLKDPipeline:
    """User-friendly inference wrapper for pretrained SpatialCL-KD checkpoints.

    Example:
        >>> from spatial_kd import SpatialCLKDPipeline
        >>> pipe = SpatialCLKDPipeline.from_pretrained(
        ...     "final_checkpoint.pt",
        ...     esm2_cache="esm2_real_640d.npz",
        ... )
        >>> res = pipe.encode_h5ad("sample_fov.h5ad")
        >>> imp = pipe.impute_markers("sample_fov.h5ad", query_markers=["PDL1", "FOXP3", "CD30"])
    """

    def __init__(
        self,
        model: SpatialCLKDModel,
        vocab: MarkerVocabulary,
        device: torch.device,
        k_neighbors: int = 24,
    ) -> None:
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.device = device
        self.k_neighbors = k_neighbors

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        esm2_cache: str | Path | None = None,
        d_model: int | None = None,
        depth: int | None = None,
        num_heads: int = 8,
        low_rank: bool = True,
        abundance_residual: bool = False,
        k_neighbors: int = 24,
        device: str = "auto",
    ) -> "SpatialCLKDPipeline":
        """Load a saved SpatialCL-KD checkpoint (auto-infers d_model and depth from weights)."""
        dev = resolve_device(device)
        ckpt = torch.load(str(checkpoint_path), map_location=dev, weights_only=False)
        state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        # Auto-infer architecture dimensions from checkpoint tensor shapes
        if d_model is None:
            d_model = int(state["final_norm.weight"].shape[0])
        if depth is None:
            block_ids = {
                int(k.split(".")[1])
                for k in state.keys()
                if k.startswith("blocks.") and k.split(".")[1].isdigit()
            }
            depth = max(block_ids) + 1 if block_ids else 5

        vocab = MarkerVocabulary(plm_dim=640)
        if esm2_cache is not None and Path(esm2_cache).exists():
            vocab.load_esm2_npz(esm2_cache)

        model = SpatialCLKDModel(
            plm_dim=640,
            d_model=d_model,
            depth=depth,
            num_heads=num_heads,
            low_rank=low_rank,
            rank_ratio=0.5,
            abundance_residual=abundance_residual,
        )
        model.load_state_dict(state, strict=False)
        return cls(model=model, vocab=vocab, device=dev, k_neighbors=k_neighbors)

    def _prepare_h5ad(
        self,
        h5ad_path: str | Path,
        max_cells: int | None = None,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], Any]:
        import anndata as ad
        from scipy.spatial import cKDTree

        adata = ad.read_h5ad(str(h5ad_path))
        if max_cells is not None and adata.n_obs > max_cells:
            rng = np.random.default_rng(seed)
            sel = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
            adata = adata[sel]

        keep_idx, keep_names = [], []
        seen: set[str] = set()
        for i, raw in enumerate(adata.var_names.tolist()):
            if is_artifact_marker(str(raw)):
                continue
            canon = canonicalize_marker(str(raw))
            if canon not in seen:
                seen.add(canon)
                keep_idx.append(i)
                keep_names.append(canon)

        x_full = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        x = np.nan_to_num(x_full[:, keep_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if "X" in adata.obs.columns and "Y" in adata.obs.columns:
            coords = np.stack(
                [
                    adata.obs["X"].to_numpy(dtype=np.float32),
                    adata.obs["Y"].to_numpy(dtype=np.float32),
                ],
                axis=1,
            )
        elif "spatial" in adata.obsm:
            coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float32)
        else:
            coords = np.zeros((len(x), 2), dtype=np.float32)
        coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

        k_use = min(self.k_neighbors, len(x))
        _, nbrs = cKDTree(coords).query(coords, k=k_use)
        if k_use < self.k_neighbors:
            nbrs = np.concatenate([nbrs, np.repeat(nbrs[:, -1:], self.k_neighbors - k_use, axis=1)], axis=1)

        return x, coords, nbrs, keep_names, adata

    @torch.no_grad()
    def encode_h5ad(
        self,
        h5ad_path: str | Path,
        batch_size: int = 256,
        max_cells: int | None = None,
    ) -> dict[str, Any]:
        """Extract single-cell (`center_embed`) and microenvironment (`niche_embed`) representations."""
        x, coords, nbrs, markers, _ = self._prepare_h5ad(h5ad_path, max_cells=max_cells)
        _, marker_plm = self.vocab.encode_markers(markers)
        m_plm_t = torch.from_numpy(marker_plm).to(self.device)
        m_mask_t = torch.ones((1, len(markers)), dtype=torch.bool, device=self.device)

        c_embs, n_embs = [], []
        n_cells = len(x)
        for start in range(0, n_cells, batch_size):
            end = min(n_cells, start + batch_size)
            b_nbrs = nbrs[start:end]
            b_expr = x[b_nbrs]
            b_pos = coords[b_nbrs]
            rel = b_pos - b_pos[:, 0:1, :]
            scale = np.sqrt(np.mean(np.sum(rel**2, axis=-1), axis=1, keepdims=True))[:, :, None] + 1e-4
            rel = np.clip(rel / scale, -5.0, 5.0).astype(np.float32)

            bsz = end - start
            out = self.model(
                torch.from_numpy(b_expr).to(self.device),
                torch.from_numpy(rel).to(self.device),
                m_plm_t.unsqueeze(0).expand(bsz, -1, -1),
                m_mask_t.expand(bsz, -1),
            )
            c_embs.append(out["center_embed"].cpu().numpy())
            n_embs.append(out["niche_embed"].cpu().numpy())

        return {
            "center_embed": np.concatenate(c_embs, axis=0),
            "niche_embed": np.concatenate(n_embs, axis=0),
            "coords": coords,
            "markers": markers,
        }

    @torch.no_grad()
    def impute_markers(
        self,
        h5ad_path: str | Path,
        query_markers: Sequence[str],
        batch_size: int = 256,
        max_cells: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Zero-shot impute expression for arbitrary target proteins (measured or unmeasured) via ESM-2."""
        encoded = self.encode_h5ad(h5ad_path, batch_size=batch_size, max_cells=max_cells)
        canon_queries = [canonicalize_marker(m) for m in query_markers]
        _, q_plm = self.vocab.encode_markers(canon_queries)
        q_plm_t = torch.from_numpy(q_plm).to(self.device)

        c_all = encoded["center_embed"]
        n_all = encoded["niche_embed"]
        preds = []
        for start in range(0, len(c_all), batch_size):
            end = min(len(c_all), start + batch_size)
            c_t = torch.from_numpy(c_all[start:end]).to(self.device)
            n_t = torch.from_numpy(n_all[start:end]).to(self.device)
            out = self.model.decode_query_markers(c_t, n_t, q_plm_t)
            if isinstance(out, tuple):
                out = out[0]
            preds.append(out.cpu().numpy())

        pred_mat = np.concatenate(preds, axis=0)  # [N_cells, Q]
        return {m: pred_mat[:, i] for i, m in enumerate(canon_queries)}
