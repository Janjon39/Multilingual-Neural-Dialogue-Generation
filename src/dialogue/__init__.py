"""Shared code for the multilingual dialogue project."""
import os
from pathlib import Path

# Keep Hugging Face downloads (mT5, the sentence-embedding model) inside the project folder,
# so they live on the same drive as the project. Must run before `transformers` is imported.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
