"""smart-eta: Zero-dependency intelligent ETA and speed estimator."""

from smart_eta.estimator import ETASnapshot, SmartETA, format_eta, format_eta_range, format_speed
from smart_eta.multifactor import MultiFactorETA
from smart_eta.stage import StageETA

__version__ = "1.3.0"
__all__ = [
    "ETASnapshot",
    "MultiFactorETA",
    "SmartETA",
    "StageETA",
    "format_eta",
    "format_eta_range",
    "format_speed",
    "__version__",
]
