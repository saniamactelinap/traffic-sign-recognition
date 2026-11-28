"""Mapping and validation helpers for the 43 GTSRB traffic sign classes."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

GTSRB_CLASSES: dict[int, str] = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}

CLASS_ID_TO_NAME: Mapping[int, str] = MappingProxyType(GTSRB_CLASSES)
NUM_CLASSES: int = len(GTSRB_CLASSES)


def validate_class_id(class_id: int) -> bool:
    """Validate whether ``class_id`` is a valid GTSRB class ID (0-42).

    Args:
        class_id: Integer class identifier to check.

    Returns:
        ``True`` if ``class_id`` is an integer (excluding ``bool``) within
        the range ``0`` through ``42``, otherwise ``False``.
    """
    if isinstance(class_id, bool) or not isinstance(class_id, int):
        return False
    return 0 <= class_id < NUM_CLASSES


def get_class_name(class_id: int) -> str:
    """Return the descriptive traffic sign name for a valid GTSRB class ID.

    Args:
        class_id: Integer class ID in the range ``0`` through ``42``.

    Returns:
        Human-readable traffic sign class name.

    Raises:
        ValueError: If ``class_id`` is not a valid GTSRB class ID (0-42).
    """
    if not validate_class_id(class_id):
        raise ValueError(
            f"Invalid GTSRB class ID: {class_id!r}. "
            f"Expected an integer between 0 and {NUM_CLASSES - 1}."
        )
    return GTSRB_CLASSES[class_id]


def get_all_class_names() -> list[str]:
    """Return all 43 GTSRB traffic sign class names in class-ID order (0-42)."""
    return [GTSRB_CLASSES[class_id] for class_id in range(NUM_CLASSES)]
