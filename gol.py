#!/usr/bin/env python
"""Process-wide key/value store.

Used to share the friction coefficients (``mu_gripper`` / ``mu_environment``)
set by :func:`framework.framework` with the analysis helpers in
``general_functions``.
"""

_global_dict = {}


def set_value(key, value):
    """Store ``value`` under ``key`` in the global dictionary."""
    _global_dict[key] = value


def get_value(key, defValue=None):
    """Return the value stored under ``key`` (``defValue`` if unset)."""
    return _global_dict.get(key, defValue)
