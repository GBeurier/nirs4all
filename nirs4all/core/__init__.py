"""The task of a target, the messages of nirs4all, and the analyses that Core runs on matrices."""

from .task_detection import detect_task_type
from .task_type import TaskType

__all__ = ["TaskType", "detect_task_type"]
