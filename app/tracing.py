"""OpenTelemetry tracing: one span per request, one child span per pipeline step.

Off unless an exporter is configured, so there is zero overhead by default:

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318      # Jaeger, Tempo, Honeycomb...
    OTEL_CONSOLE=1                                          # print spans to stderr

Langfuse ingests OTLP directly - point the standard env vars at it:

    OTEL_EXPORTER_OTLP_ENDPOINT=https://cloud.langfuse.com/api/public/otel
    OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64 public_key:secret_key>

Each step span records the sizes of what it produced (`retrieved`, `kept`, ...) so a
slow or empty step is visible without reading logs.
"""

from __future__ import annotations

import functools
import os
from contextlib import nullcontext

_tracer = None  # None = not set up yet, False = disabled


def _get_tracer():
    global _tracer
    if _tracer is None:
        _tracer = False
        otlp = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        if not otlp and os.environ.get("OTEL_CONSOLE") != "1":
            return None
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import (
                BatchSpanProcessor,
                ConsoleSpanExporter,
                SimpleSpanProcessor,
            )
        except ImportError:
            return None
        provider = TracerProvider(resource=Resource.create({"service.name": "citewise"}))
        if otlp:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            # Serverless instances freeze between requests, so export synchronously there.
            processor = SimpleSpanProcessor if os.environ.get("VERCEL") else BatchSpanProcessor
            provider.add_span_processor(processor(OTLPSpanExporter()))
        else:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("citewise")
    return _tracer or None


def span(name: str, **attributes):
    tracer = _get_tracer()
    if tracer is None:
        return nullcontext()
    return tracer.start_as_current_span(
        name, attributes={k: v for k, v in attributes.items() if v is not None}
    )


def traced(name: str):
    """Wrap a graph node in a span and record the size of each list it returns."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(state):
            with span(f"rag.{name}") as current:
                result = fn(state)
                if current is not None and isinstance(result, dict):
                    for key, value in result.items():
                        if isinstance(value, list):
                            current.set_attribute(f"rag.{key}", len(value))
                        elif isinstance(value, (bool, int, str)) and key != "answer":
                            current.set_attribute(f"rag.{key}", value)
                return result

        return wrapper

    return decorate
