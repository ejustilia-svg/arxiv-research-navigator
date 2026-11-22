from __future__ import annotations

from typing import Literal

from ...config import settings
from .base import PaperSource
from .production import ProductionSource
from .test import TestSource


def get_source(mode: Literal["test", "production"]) -> PaperSource:
    if mode == "production":
        return ProductionSource(settings.production_stub_count)
    return TestSource(settings.papers_path, settings.chunks_path)