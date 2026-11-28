"""Consolidated research registry and reproducible report generation for GTSRB experiments."""

from __future__ import annotations

from typing import Any

from ml.research.registry import (
    DEFAULT_REPORTS_DIR,
    REQUIRED_SOURCE_FILES,
    ExperimentRecord,
    ExperimentRegistry,
    build_experiment_registry,
)

__all__ = [
    "DEFAULT_CONSOLIDATION_DIR",
    "DEFAULT_REPORTS_DIR",
    "REQUIRED_SOURCE_FILES",
    "ExperimentRecord",
    "ExperimentRegistry",
    "build_experiment_registry",
    "generate_research_consolidation",
]


def __getattr__(name: str) -> Any:
    if name in ("DEFAULT_CONSOLIDATION_DIR", "generate_research_consolidation"):
        from ml.research import report

        return getattr(report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
