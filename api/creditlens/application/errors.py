from __future__ import annotations


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class NoChampion(Exception):
    """The registry has no champion model: the service cannot decide anything."""
