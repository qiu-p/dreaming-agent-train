"""Shared CLI launch contracts; no memory policies, hooks or task dependencies.

Host adapters and training collectors use the same driver. An intervention is
installed separately and never activated by selecting a driver.
"""

from .drivers import HarnessDriver, ModelBinding, get_driver, known_harnesses

__all__ = ["HarnessDriver", "ModelBinding", "get_driver", "known_harnesses"]
