from __future__ import annotations

try:
    from prometheus_client import Counter, Histogram, generate_latest

    SEARCH_REQUESTS = Counter("search_requests_total", "Total search requests", ["endpoint"])
    SEARCH_LATENCY = Histogram("search_latency_seconds", "Search request latency", ["endpoint"])
    ZERO_RESULTS = Counter("search_zero_results_total", "Zero-result searches")
except Exception:  # pragma: no cover
    SEARCH_REQUESTS = None
    SEARCH_LATENCY = None
    ZERO_RESULTS = None


def metrics_payload() -> bytes:
    try:
        from prometheus_client import generate_latest

        return generate_latest()
    except Exception:
        return b"prometheus_client_not_installed 0\n"

