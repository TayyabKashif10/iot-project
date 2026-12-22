"""Colours shared by every figure, video and the live view."""

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
ARM = {"v2v": "#257de0", "local": "#f47230", "oracle": "#00b894", "cautious": "#f2a600", "none": "#8c8c8c"}
ARM_NAME = {"v2v": "V2V", "local": "Local sensing only", "oracle": "Perfect information", "cautious": "Local, slows at corners",
            "none": "No avoidance"}
# NORMAL, WARN, BRAKE, EMERGENCY: always shown with the state's name as well
STATE = ["#7d8794", "#fbb315", "#f18a59", "#dc3c3d"]
STATE_NAME = ["cruising", "warning", "braking", "emergency braking"]
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def rgb(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
