"""Modular task registry for the FeatherLens command line interface.

Task modules register a :class:`~src.models.contracts.TaskHandler` at import
time.  The CLI imports the optional sibling modules in
:data:`_OPTIONAL_TASK_MODULES` so a teammate can add ``colorization.py`` or
``caption.py`` without editing ``src/cli.py``.
"""
from __future__ import annotations

import importlib
from typing import Final

from src.models.contracts import TaskHandler

__all__ = [
    "clear_registry",
    "discover_tasks",
    "enforce_official_test_guard",
    "get_task",
    "list_tasks",
    "register_task",
    "unregister_task",
]

_OPTIONAL_TASK_MODULES: Final[tuple[str, ...]] = (
    "src.cli_tasks.colorization",
    "src.cli_tasks.caption",
)

_REGISTRY: dict[str, TaskHandler] = {}


def _normalize_name(name: str) -> str:
    """Return the canonical registry key for ``name``."""
    if not isinstance(name, str):
        raise TypeError("task name must be a string")
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("task name must be a non-empty string")
    return normalized


def _registered_names() -> str:
    return ", ".join(list_tasks()) or "<none>"


def register_task(
    name: str, handler: TaskHandler, *, overwrite: bool = False
) -> None:
    """Register ``handler`` under the normalized ``name``.

    Duplicate names raise ``ValueError`` unless ``overwrite`` is true.
    """
    key = _normalize_name(name)
    if not isinstance(handler, TaskHandler):
        raise TypeError(
            f"handler for task '{key}' must satisfy the TaskHandler protocol "
            "(name, train, evaluate, predict)"
        )
    if key in _REGISTRY and not overwrite:
        raise ValueError(
            f"task '{key}' is already registered; pass overwrite=True to replace it"
        )
    _REGISTRY[key] = handler


def unregister_task(name: str) -> None:
    """Remove the task registered under ``name``."""
    key = _normalize_name(name)
    if key not in _REGISTRY:
        raise KeyError(
            f"task '{key}' is not registered; registered tasks: {_registered_names()}"
        )
    del _REGISTRY[key]


def clear_registry() -> None:
    """Remove every registered task (primarily for isolated tests)."""
    _REGISTRY.clear()


def get_task(name: str) -> TaskHandler:
    """Return the handler registered under ``name``."""
    key = _normalize_name(name)
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"task '{key}' is not registered; registered tasks: {_registered_names()}"
        ) from None


def list_tasks() -> list[str]:
    """Return registered task names in sorted order."""
    return sorted(_REGISTRY)


def _is_missing_optional_module(
    error: ModuleNotFoundError, module_name: str
) -> bool:
    """Return true only when ``module_name`` itself is absent.

    A nested ``ModuleNotFoundError`` raised by an existing task module (for
    example, a missing third-party dependency) must propagate so real import
    bugs are never hidden.
    """
    if error.name is not None:
        return error.name == module_name
    message = str(error)
    return f"'{module_name}'" in message or f'"{module_name}"' in message


def discover_tasks() -> list[str]:
    """Import optional task modules and return every registered task name.

    Missing sibling modules are ignored.  Import errors raised from inside an
    existing module are propagated.
    """
    for module_name in _OPTIONAL_TASK_MODULES:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if _is_missing_optional_module(error, module_name):
                continue
            raise
    return list_tasks()


def enforce_official_test_guard(
    partition: str, allow_official_test: bool
) -> None:
    """Require explicit opt-in before an official test partition is opened."""
    if str(partition).strip().lower() == "test" and not allow_official_test:
        raise ValueError(
            "Evaluating official test requires --allow-official-test explicitly"
        )
