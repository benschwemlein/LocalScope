"""Callbacks a caller passes in to follow a long operation.

Progress goes through these and not the logging module because the GUI and
the CLI each show it to the user in their own way.
"""

from collections.abc import Callable

LogFn = Callable[[str], object]
ProgressFn = Callable[[int, int], object]   # (done, total)
StepFn = Callable[[int, str], object]       # (step number, label)
TokenFn = Callable[[str], object]           # one piece of a streamed answer
