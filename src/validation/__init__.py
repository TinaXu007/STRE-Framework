"""
GWAS Validation Pipeline

End-to-end validation pipeline that chains PROVGEN and REGenOV for
validating GWAS results.
"""

from .pipeline import (
    run_full_validation_pipeline,
    ValidationResult
)

from .metrics import (
    DetectionMetrics,
    compute_confusion_matrix,
    compute_precision_recall_f1
)

__all__ = [
    'run_full_validation_pipeline',
    'ValidationResult',
    'DetectionMetrics',
    'compute_confusion_matrix',
    'compute_precision_recall_f1'
]
