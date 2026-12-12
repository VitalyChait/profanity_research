"""The error a placeholder component raises on a profile that forbids placeholders.

Some components have lightweight CPU stand-ins so the offline test pipeline can run end to end without
model weights: the methods' CPU fixture modes and the lexicon "MLM" substitution. Their outputs are not
scientifically meaningful. Each stand-in runs only when the active hardware profile sets
``allow_placeholders: true`` (only ``cpu_debug`` does). The methods check that flag before they enter
fixture mode, and ``methods.actions.execute_moderation_action`` raises :class:`PlaceholderBackendError`
when ``mlm_substitute`` has no real recomposer outside fixture mode.
"""

from __future__ import annotations


class PlaceholderBackendError(RuntimeError):
    """Raised when a placeholder component would run on a profile that forbids placeholders."""
