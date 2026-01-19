"""
Detection Metrics for GWAS Validation

Data structures and functions for tracking validation metrics including
confusion matrix elements and derived metrics.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np


@dataclass
class DetectionMetrics:
    """Track confusion matrix metrics for error detection."""
    true_positives: int = 0   # Error injected AND detected
    false_positives: int = 0  # No error BUT flagged
    true_negatives: int = 0   # No error AND not flagged
    false_negatives: int = 0  # Error injected BUT NOT detected

    delta_mafs: List[float] = field(default_factory=list)

    def record_detection(self,
                         delta_maf: Optional[float],
                         error_injected: bool,
                         is_flagged: bool) -> None:
        """Record a single detection result."""
        if delta_maf is not None:
            self.delta_mafs.append(delta_maf)

        if error_injected:
            if is_flagged:
                self.true_positives += 1
            else:
                self.false_negatives += 1
        else:
            if is_flagged:
                self.false_positives += 1
            else:
                self.true_negatives += 1

    @property
    def total(self) -> int:
        return (self.true_positives + self.false_positives +
                self.true_negatives + self.false_negatives)

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        return (self.true_positives + self.true_negatives) / self.total if self.total > 0 else 0.0

    @property
    def detection_rate(self) -> float:
        """Detection rate = TP / (TP + FN)"""
        return self.recall

    def to_dict(self) -> Dict:
        return {
            'TP': self.true_positives,
            'FP': self.false_positives,
            'TN': self.true_negatives,
            'FN': self.false_negatives,
            'Total': self.total,
            'Precision': self.precision,
            'Recall': self.recall,
            'F1': self.f1_score,
            'Accuracy': self.accuracy,
            'Avg_Delta_MAF': np.mean(self.delta_mafs) if self.delta_mafs else 0,
            'Max_Delta_MAF': max(self.delta_mafs) if self.delta_mafs else 0
        }


def compute_confusion_matrix(y_true: List[bool],
                             y_pred: List[bool]) -> Dict[str, int]:
    """
    Compute confusion matrix from true labels and predictions.

    Args:
        y_true: List of true labels (True = error present)
        y_pred: List of predictions (True = flagged as error)

    Returns:
        Dict with TP, FP, TN, FN counts
    """
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    return {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}


def compute_precision_recall_f1(cm: Dict[str, int]) -> Dict[str, float]:
    """
    Compute precision, recall, and F1 from confusion matrix.

    Args:
        cm: Dict with TP, FP, TN, FN counts

    Returns:
        Dict with Precision, Recall, F1, Accuracy
    """
    tp, fp, tn, fn = cm['TP'], cm['FP'], cm['TN'], cm['FN']
    total = tp + fp + tn + fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / total if total > 0 else 0

    return {
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Accuracy': accuracy
    }
