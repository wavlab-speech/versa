#!/usr/bin/env python3

# Copyright 2025 Jiatong Shi
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)


"""Metric interfaces, discovery metadata, factories, and suites."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import logging


class MetricCategory(Enum):
    """Describe whether a metric needs paired, unpaired, or no reference audio."""

    INDEPENDENT = "independent"
    DEPENDENT = "dependent"
    NON_MATCH = "non_match"
    DISTRIBUTIONAL = "distributional"


class MetricType(Enum):
    """Declare the kind of value exposed by a registered metric."""

    STRING = "string"
    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    LIST = "list"
    DICT = "dict"
    TUPLE = "tuple"
    ARRAY = "array"
    TIME = "time"


@dataclass
class MetricMetadata:
    """Describe metric inputs, dependencies, capabilities, and provenance.

    ``requires_multiple_sources`` means an ordered collection of source
    waveforms is required, rather than a single waveform."""

    name: str
    category: MetricCategory
    metric_type: MetricType
    requires_reference: bool
    requires_text: bool
    gpu_compatible: bool
    auto_install: bool
    dependencies: List[str]
    description: str
    paper_reference: Optional[str] = None
    implementation_source: Optional[str] = None
    requires_multiple_sources: bool = False


class MetricRegistry:
    """Centralized registry for all metrics with automatic discovery."""

    def __init__(self):
        """Create empty maps for metric classes, metadata, and aliases."""
        self._metrics: Dict[str, type] = {}
        self._metadata: Dict[str, MetricMetadata] = {}
        self._aliases: Dict[str, str] = {}

    def register(
        self, metric_class: type, metadata: MetricMetadata, aliases: List[str] = None
    ):
        """Register a metric with its metadata."""
        self._metrics[metadata.name] = metric_class
        self._metadata[metadata.name] = metadata

        # Register aliases
        if aliases:
            for alias in aliases:
                self._aliases[alias] = metadata.name

    def get_metric(self, name: str) -> type:
        """Get metric class by name or alias."""
        real_name = self._aliases.get(name, name)
        return self._metrics.get(real_name)

    def get_metadata(self, name: str) -> MetricMetadata:
        """Get metric metadata by name or alias."""
        real_name = self._aliases.get(name, name)
        return self._metadata.get(real_name)

    def get_aliases(self, name: str) -> List[str]:
        """Get aliases registered for a metric name or alias."""
        real_name = self._aliases.get(name, name)
        return sorted(
            alias
            for alias, metric_name in self._aliases.items()
            if metric_name == real_name
        )

    def list_aliases(self) -> Dict[str, str]:
        """List registered aliases mapped to canonical metric names."""
        return dict(sorted(self._aliases.items()))

    def list_metrics(
        self, category: MetricCategory = None, metric_type: MetricType = None
    ) -> List[str]:
        """List available metrics with optional filtering."""
        metrics = []
        for name, metadata in self._metadata.items():
            if category and metadata.category != category:
                continue
            if metric_type and metadata.metric_type != metric_type:
                continue
            metrics.append(name)
        return sorted(metrics)


class BaseMetric(ABC):
    """Abstract base class for all metrics."""

    def __init__(self, config: Dict[str, Any] = None):
        """Store configuration and immediately run the subclass setup hook.

        Setup may load models or download assets; discovery should use metadata
        instead of constructing metric instances."""
        self.config = config or {}
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup()

    @abstractmethod
    def _setup(self):
        """Initialize metric-specific components."""
        pass

    @abstractmethod
    def compute(
        self, predictions: Any, references: Any = None, metadata: Dict[str, Any] = None
    ) -> Any:
        """Compute the metric score."""
        pass

    @abstractmethod
    def get_metadata(self) -> MetricMetadata:
        """Return metric metadata."""
        pass

    def validate_inputs(self, predictions: Any, references: Any = None) -> bool:
        """Validate input data before computation."""
        return True

    def preprocess(self, data: Any) -> Any:
        """Preprocess data before metric computation."""
        return data

    def postprocess(self, scores: Any) -> Any:
        """Postprocess scores after computation."""
        return scores


class GPUMetric(BaseMetric):
    """Base class for GPU-compatible metrics."""

    def __init__(self, config: Dict[str, Any] = None, device: str = "cuda"):
        """Set the target device before running metric-specific initialization."""
        self.device = device
        super().__init__(config)

    def to_device(self, data: Any) -> Any:
        """Move data to specified device."""
        if hasattr(data, "to"):
            return data.to(self.device)
        return data


class IncompleteMetricResult(RuntimeError):
    """Carry usable output from an attempt that should stay pending on resume."""

    def __init__(self, message, results):
        """Retain the partial result in the metric's normal output format."""
        super().__init__(message)
        self.results = results


class MetricFactory:
    """Factory for creating metric instances with dependency management."""

    def __init__(self, registry: MetricRegistry):
        """Bind a registry and initialize the cache of dependency import results."""
        self.registry = registry
        self._dependency_cache = {}
        self.logger = logging.getLogger(self.__class__.__name__)

    def create_metric(self, name: str, config: Dict[str, Any] = None) -> BaseMetric:
        """Create a metric instance with proper dependency resolution."""
        metadata = self.registry.get_metadata(name)
        metric_class = self.registry.get_metric(name)

        if not metric_class:
            raise ValueError(f"Metric '{name}' not found in registry")

        # Check and install dependencies
        if metadata:
            self._ensure_dependencies(metadata.dependencies)

        return metric_class(config)

    def create_metric_suite(
        self, metric_names: List[str], config: Dict[str, Any] = None
    ) -> "MetricSuite":
        """Create a suite of metrics."""
        metrics = {}
        config = config or {}
        for name in metric_names:
            metrics[name] = self.create_metric(name, config.get(name, {}))
        return MetricSuite(metrics)

    def _ensure_dependencies(self, dependencies: List[str]):
        """Ensure all dependencies are available."""
        for dep in dependencies:
            if dep not in self._dependency_cache:
                try:
                    __import__(dep)
                    self._dependency_cache[dep] = True
                except ImportError:
                    self.logger.warning(f"Dependency '{dep}' not available")
                    self._dependency_cache[dep] = False


class MetricSuite:
    """Container for multiple metrics with batch processing capabilities."""

    def __init__(self, metrics: Dict[str, BaseMetric]):
        """Retain the supplied name-to-instance mapping for suite evaluation."""
        self.metrics = metrics
        self.logger = logging.getLogger(self.__class__.__name__)

    def __len__(self) -> int:
        """Return the number of metric instances in this suite."""
        return len(self.metrics)

    def compute_all(
        self, predictions: Any, references: Any = None, metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Compute all metrics in the suite, mapping a failed metric to None."""
        return {
            name: value if error is None else None
            for name, (value, error) in self.compute_all_detailed(
                predictions, references, metadata
            ).items()
        }

    def compute_all_detailed(
        self, predictions: Any, references: Any = None, metadata: Dict[str, Any] = None
    ) -> Dict[str, tuple]:
        """Compute every metric, returning its value and failure separately.

        Each entry is a ``(value, error)`` pair. Ordinary exceptions have a null
        value. IncompleteMetricResult retains its partial value so the scorer
        can serialize it while recording the attempt as failed."""
        results = {}
        for name, metric in self.metrics.items():
            try:
                results[name] = (
                    metric.compute(predictions, references, metadata),
                    None,
                )
            except IncompleteMetricResult as e:
                self.logger.warning("Incomplete result for metric '%s': %s", name, e)
                results[name] = (e.results, e)
            except Exception as e:
                self.logger.error(
                    f"Error computing metric '{name}': {e}", exc_info=True
                )
                results[name] = (None, e)
        return results

    def compute_parallel(
        self,
        predictions: Any,
        references: Any = None,
        metadata: Dict[str, Any] = None,
        n_workers: int = 4,
    ) -> Dict[str, Any]:
        """Compute metrics in parallel."""
        raise NotImplementedError(
            "MetricSuite.compute_parallel is not implemented. "
            "Use compute_all or add a metric-specific batching strategy."
        )

    def filter_by_category(self, category: MetricCategory) -> "MetricSuite":
        """Filter metrics by category."""
        filtered_metrics = {
            name: metric
            for name, metric in self.metrics.items()
            if metric.get_metadata().category == category
        }
        return MetricSuite(filtered_metrics)
