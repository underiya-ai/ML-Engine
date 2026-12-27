"""
Stand-in for the server settings in a downloaded model: no .env, no database, no secrets.
Pretrained models (text, images) are read from the model_cache folder next to the model.
"""

import os
from pathlib import Path


class Settings:
    def __init__(self):
        cache = os.environ.get("MLENGINE_MODEL_CACHE") or Path(__file__).resolve().parents[2] / "model_cache"
        self.nlp_model_dir = Path(cache)
        self.storage_root = Path(cache).parent
        self.worker_cpus = None
        self.image_max_pixels = 25_000_000


def get_settings() -> Settings:
    return Settings()
