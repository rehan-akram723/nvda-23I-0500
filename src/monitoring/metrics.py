"""Prometheus metrics definitions with pre-initialized label series."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total",
    "Total accepted prediction and abstention records submitted",
    ["status"],
)
DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total",
    "Total data validation failures encountered during snapshot checks",
)
DRIFT_DETECTED = Gauge(
    "nvda_drift_detected",
    "Whether actionable statistical drift or performance bias is currently detected (0 or 1)",
)
MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total",
    "Total autonomous model retrain outcomes",
    ["outcome"],
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing latency in seconds excluding polling wait time",
)
SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total",
    "Total failed prediction or central evidence submission attempts",
)

# Operational gauges/counters for Grafana dashboard
DRIFT_STATISTIC = Gauge(
    "nvda_drift_statistic",
    "Latest maximum statistical drift or bias score",
)
MATURED_BRIER_SCORE = Gauge(
    "nvda_matured_brier_score",
    "Realized Brier score across matured prediction outcomes",
)
MATURED_ACCURACY = Gauge(
    "nvda_matured_accuracy",
    "Realized directional accuracy across matured prediction outcomes",
)
MODEL_READY = Gauge(
    "nvda_model_ready",
    "Whether a valid active serving model is currently loaded (1 or 0)",
)
EVIDENCE_PENDING = Gauge(
    "nvda_evidence_pending",
    "Number of central evidence records queued for delivery",
)
EVENTS_PROCESSED_TOTAL = Counter(
    "nvda_events_processed_total",
    "Total replay events processed to completion",
)

# Pre-initialize label series so /metrics exposes all required names before the first event
PREDICTIONS_TOTAL.labels(status="PREDICTED")
PREDICTIONS_TOTAL.labels(status="ABSTAINED")
MODEL_RETRAINS_TOTAL.labels(outcome="promoted")
MODEL_RETRAINS_TOTAL.labels(outcome="rejected")
MODEL_RETRAINS_TOTAL.labels(outcome="failed")
DRIFT_DETECTED.set(0)
DRIFT_STATISTIC.set(0.0)
MODEL_READY.set(0)
EVIDENCE_PENDING.set(0)
