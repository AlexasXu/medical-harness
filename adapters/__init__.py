"""Input adapters for open healthcare interoperability formats."""

from .fhir_r4 import import_fhir_source, load_fhir_resources

__all__ = ["import_fhir_source", "load_fhir_resources"]
