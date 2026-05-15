"""
Defect RAG (Retrieval-Augmented Generation) knowledge base for power infrastructure inspection.

Architecture:
  - Knowledge base: per-category image patches stored on disk with JSON metadata
  - Embeddings: CLIP ViT-B/32 visual embeddings
  - Index: FAISS flat L2 index per category (rebuilt on demand)
  - Retrieval: top-K nearest neighbors by cosine similarity
  - Usage: after Gemma initial judgment, retrieve similar known patches and
           feed them to a second Gemma call for final verdict

Directory layout:
  <kb_root>/
    insulator/
      normal/          ← confirmed-normal patches
      defective/       ← confirmed-defective patches
      pending/         ← auto-ingested, awaiting human review
    power_line/
      normal/
      defective/
      pending/
    ...
    metadata.json      ← {patch_id: {category, label, defect_code, confidence,
                                      source_image, reviewed, notes}}
    index/             ← FAISS .index files + id mapping .json
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# CLIP embedder (lazy-loaded singleton)
# ---------------------------------------------------------------------------

_clip_model: Any = None
_clip_preprocess: Any = None
_clip_device: str = "cpu"


def _get_clip():
    global _clip_model, _clip_preprocess, _clip_device
    if _clip_model is None:
        import clip
        # Use CPU only — MPS causes segfaults in subprocess/multiprocessing contexts
        # and CLIP inference is fast enough on CPU for patch embedding
        _clip_device = "cpu"
        _clip_model, _clip_preprocess = clip.load("ViT-B/32", device=_clip_device)
        _clip_model.eval()
    return _clip_model, _clip_preprocess, _clip_device


def embed_image(img: Image.Image) -> np.ndarray:
    """Return L2-normalised CLIP embedding for a PIL image, shape (512,)."""
    import torch
    model, preprocess, device = _get_clip()
    tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(tensor)
    feat = feat.float().cpu().numpy()[0]
    feat /= np.linalg.norm(feat) + 1e-8
    return feat


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------

CATEGORIES = ["insulator", "power_line", "utility_pole", "support_pole"]
LABELS = ["normal", "defective", "pending"]


class DefectKnowledgeBase:
    """
    Manages the patch knowledge base and FAISS retrieval index.

    Parameters
    ----------
    kb_root : path to knowledge base root directory
    auto_load : if True, load existing metadata and rebuild index on init
    """

    def __init__(self, kb_root: str | Path, auto_load: bool = True) -> None:
        self.kb_root = Path(kb_root)
        self.meta_path = self.kb_root / "metadata.json"
        self.index_dir = self.kb_root / "index"
        self._metadata: dict[str, dict[str, Any]] = {}
        self._indexes: dict[str, Any] = {}          # category → np.ndarray (N, 512)
        self._index_ids: dict[str, list[str]] = {}  # category → [patch_id, ...]

        self._ensure_dirs()
        if auto_load:
            self._load_metadata()
            self._build_indexes()

    # ------------------------------------------------------------------
    # Directory / metadata helpers
    # ------------------------------------------------------------------

    def _ensure_dirs(self) -> None:
        for cat in CATEGORIES:
            for label in LABELS:
                (self.kb_root / cat / label).mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(exist_ok=True)

    def _load_metadata(self) -> None:
        if self.meta_path.exists():
            with self.meta_path.open(encoding="utf-8") as f:
                self._metadata = json.load(f)

    def _save_metadata(self) -> None:
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def _build_indexes(self) -> None:
        """Build one numpy embedding matrix per category for cosine similarity search."""
        for cat in CATEGORIES:
            ids = [pid for pid, m in self._metadata.items()
                   if m["category"] == cat and m["label"] in ("normal", "defective")]
            if not ids:
                continue
            embs = []
            valid_ids = []
            for pid in ids:
                emb = self._load_embedding(pid)
                if emb is not None:
                    embs.append(emb)
                    valid_ids.append(pid)
            if not embs:
                continue
            # Stack into (N, 512) matrix; rows are already L2-normalised
            self._indexes[cat] = np.stack(embs).astype(np.float32)
            self._index_ids[cat] = valid_ids

    def rebuild_index(self, category: str | None = None) -> None:
        """Rebuild index for one or all categories."""
        cats = [category] if category else CATEGORIES
        for cat in cats:
            if cat in self._indexes:
                del self._indexes[cat]
            if cat in self._index_ids:
                del self._index_ids[cat]
        self._build_indexes()

    def _emb_path(self, patch_id: str) -> Path:
        return self.index_dir / f"{patch_id}.npy"

    def _save_embedding(self, patch_id: str, emb: np.ndarray) -> None:
        np.save(str(self._emb_path(patch_id)), emb)

    def _load_embedding(self, patch_id: str) -> np.ndarray | None:
        p = self._emb_path(patch_id)
        if p.exists():
            return np.load(str(p)).astype(np.float32)
        return None

    # ------------------------------------------------------------------
    # Add / remove patches
    # ------------------------------------------------------------------

    def add_patch(
        self,
        img: Image.Image,
        category: str,
        label: str,                 # "normal" | "defective" | "pending"
        defect_code: str = "",      # e.g. "断股", "" for normal
        confidence: str = "",       # "HIGH" | "MED" | ""
        source_image: str = "",
        notes: str = "",
        reviewed: bool = False,
        patch_id: str | None = None,
    ) -> str:
        """
        Add a patch to the knowledge base.
        Returns the patch_id.
        """
        assert label in LABELS, f"label must be one of {LABELS}"
        assert category in CATEGORIES, f"unknown category: {category}"

        pid = patch_id or str(uuid.uuid4())[:16]
        # Save image
        img_path = self.kb_root / category / label / f"{pid}.jpg"
        img.convert("RGB").save(img_path, quality=92)
        # Compute and save embedding
        emb = embed_image(img)
        self._save_embedding(pid, emb)
        # Update metadata
        self._metadata[pid] = {
            "category": category,
            "label": label,
            "defect_code": defect_code,
            "confidence": confidence,
            "source_image": source_image,
            "notes": notes,
            "reviewed": reviewed,
            "img_path": str(img_path),
        }
        self._save_metadata()
        # Update in-memory index if label is reviewd (not pending)
        if label in ("normal", "defective"):
            self._add_to_index(category, pid, emb)
        return pid

    def _add_to_index(self, category: str, patch_id: str, emb: np.ndarray) -> None:
        emb32 = emb.astype(np.float32)
        if category not in self._indexes:
            self._indexes[category] = emb32[None]
            self._index_ids[category] = []
        else:
            self._indexes[category] = np.vstack([self._indexes[category], emb32[None]])
        self._index_ids[category].append(patch_id)

    def remove_patch(self, patch_id: str) -> bool:
        """Remove a patch from KB. Returns True if found."""
        meta = self._metadata.pop(patch_id, None)
        if meta is None:
            return False
        # Remove files
        img_path = Path(meta["img_path"])
        img_path.unlink(missing_ok=True)
        self._emb_path(patch_id).unlink(missing_ok=True)
        self._save_metadata()
        # Rebuild index for affected category (FAISS flat doesn't support removal)
        self.rebuild_index(meta["category"])
        return True

    def update_patch(self, patch_id: str, **kwargs: Any) -> bool:
        """Update metadata fields for a patch (label, defect_code, notes, reviewed, etc.)."""
        if patch_id not in self._metadata:
            return False
        old_label = self._metadata[patch_id]["label"]
        old_cat = self._metadata[patch_id]["category"]
        self._metadata[patch_id].update(kwargs)
        new_label = self._metadata[patch_id]["label"]
        # Move image file if label changed
        if "label" in kwargs and kwargs["label"] != old_label:
            old_path = Path(self._metadata[patch_id]["img_path"])
            new_path = self.kb_root / old_cat / new_label / f"{patch_id}.jpg"
            if old_path.exists():
                shutil.move(str(old_path), str(new_path))
            self._metadata[patch_id]["img_path"] = str(new_path)
        self._save_metadata()
        # Rebuild index if label or category changed
        if "label" in kwargs or "category" in kwargs:
            self.rebuild_index(old_cat)
        return True

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query_img: Image.Image,
        category: str,
        k: int = 4,
        min_similarity: float = 0.15,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-K most similar patches from the knowledge base.

        Returns list of dicts:
          {patch_id, label, defect_code, similarity, img_path, notes}
        Sorted by descending similarity.
        Only returns patches with similarity >= min_similarity.
        Returns [] if index is empty for this category.
        """
        matrix = self._indexes.get(category)  # shape (N, 512)
        ids = self._index_ids.get(category, [])
        if matrix is None or len(ids) == 0:
            return []

        emb = embed_image(query_img).astype(np.float32)  # shape (512,)
        # Cosine similarity via dot product (both sides L2-normalised)
        sims = matrix @ emb  # shape (N,)
        k_actual = min(k, len(ids))
        top_idxs = np.argsort(sims)[::-1][:k_actual]

        results = []
        for idx in top_idxs:
            sim = float(sims[idx])
            if sim < min_similarity:
                continue
            pid = ids[idx]
            meta = self._metadata.get(pid, {})
            results.append({
                "patch_id": pid,
                "label": meta.get("label", ""),
                "defect_code": meta.get("defect_code", ""),
                "confidence": meta.get("confidence", ""),
                "similarity": round(sim, 4),
                "img_path": meta.get("img_path", ""),
                "notes": meta.get("notes", ""),
                "source_image": meta.get("source_image", ""),
            })
        return results

    # ------------------------------------------------------------------
    # Stats / listing
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cat in CATEGORIES:
            patches = {l: 0 for l in LABELS}
            for m in self._metadata.values():
                if m["category"] == cat:
                    patches[m["label"]] = patches.get(m["label"], 0) + 1
            out[cat] = patches
        return out

    def list_patches(
        self,
        category: str | None = None,
        label: str | None = None,
        reviewed: bool | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        for pid, m in self._metadata.items():
            if category and m["category"] != category:
                continue
            if label and m["label"] != label:
                continue
            if reviewed is not None and m.get("reviewed") != reviewed:
                continue
            results.append({"patch_id": pid, **m})
        return results

    def patch_image(self, patch_id: str) -> Image.Image | None:
        meta = self._metadata.get(patch_id)
        if meta is None:
            return None
        p = Path(meta["img_path"])
        if not p.exists():
            return None
        return Image.open(p).convert("RGB")
