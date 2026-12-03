#!/usr/bin/env python
"""Container-conversion helpers.

``xlist`` turns every (nested) ``tuple`` into a ``list``; ``xtuple`` turns
every (nested) ``list`` into a ``tuple``.  Scalars are returned unchanged.
"""


def xlist(a):
    """Recursively convert all tuple elements of ``a`` into lists."""
    if isinstance(a, (int, str, float)):
        return a
    elif isinstance(a, set):
        return {xlist(i) for i in a}
    elif isinstance(a, list):
        return [xlist(i) for i in a]
    elif isinstance(a, tuple):
        return [xlist(i) for i in a]
    elif isinstance(a, dict):
        return {xlist(key): xlist(value) for key, value in a.items()}


def xtuple(a):
    """Recursively convert all list elements of ``a`` into tuples."""
    if isinstance(a, (int, str, float)):
        return a
    elif isinstance(a, set):
        return {xtuple(i) for i in a}
    elif isinstance(a, list):
        return tuple([xtuple(i) for i in a])
    elif isinstance(a, tuple):
        return tuple([xtuple(i) for i in a])
    elif isinstance(a, dict):
        return {xtuple(key): xtuple(value) for key, value in a.items()}
