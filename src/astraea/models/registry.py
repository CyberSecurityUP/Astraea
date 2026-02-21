from __future__ import annotations

import threading
from typing import Any

from astraea.models.base import BaseDetector

_lock = threading.Lock()
_registry_instance = None


class ModelRegistry:
    def __init__(self):
        self._classes: dict[str, tuple[type[BaseDetector], dict[str, Any]]] = {}
        self._instances: dict[str, BaseDetector] = {}
        self._lock = threading.Lock()

    def register(self, name: str, detector_class: type[BaseDetector], **kwargs) -> None:
        self._classes[name] = (detector_class, kwargs)

    def get(self, name: str) -> BaseDetector:
        if name not in self._instances:
            with self._lock:
                if name not in self._instances:
                    if name not in self._classes:
                        raise KeyError(f"Model '{name}' not registered")
                    cls, kwargs = self._classes[name]
                    instance = cls(**kwargs)
                    instance.ensure_loaded()
                    self._instances[name] = instance
        return self._instances[name]

    def list_models(self) -> list[str]:
        return list(self._classes.keys())


def get_registry() -> ModelRegistry:
    global _registry_instance
    if _registry_instance is None:
        with _lock:
            if _registry_instance is None:
                _registry_instance = ModelRegistry()
    return _registry_instance
