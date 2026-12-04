"""Gesture names used in the acquisition system mapped to the codes P1 to P12.

The codes follow the segment numbering of the project (thumb-finger-typing, semg-device):
P1 to P3 index finger (tip, middle, base), P4 to P6 middle finger, P7 to P9 ring finger,
P10 to P12 little finger. "Atas" is the tip, "Tengah" the middle and "Bawah" the base.

Confirm this table against the admin gesture list before a release (semg-dataset/data/gestures.csv).
"""
from __future__ import annotations

from typing import Dict

GESTURE_CODES: Dict[str, str] = {
    "Telunjuk Atas": "P1", "Telunjuk Tengah": "P2", "Telunjuk Bawah": "P3",
    "Middle Atas": "P4", "Middle Tengah": "P5", "Middle Bawah": "P6",
    "Manis Atas": "P7", "Manis Tengah": "P8", "Manis Bawah": "P9",
    "Kelingking Atas": "P10", "Kelingking Tengah": "P11", "Kelingking Bawah": "P12",
}


def to_gesture_code(name: str) -> str:
    """Return the P-code for a gesture name. Unknown names (and P-codes) are returned unchanged."""
    key = name.strip()
    return GESTURE_CODES.get(key, key)
