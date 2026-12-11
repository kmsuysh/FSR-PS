"""Synthetic environment used in the learned-score and AR(1) experiments."""

from dataclasses import dataclass

from policy_comparison.benchmark import Config as PolicyConfig


@dataclass(frozen=True)
class Config(PolicyConfig):
    """Keep the diagnostic environment and channel draws separate from the policy comparison."""

    environment_seed: int = 42
    feature_trace_tag: int = 222
    channel_trace_tag: int = 232
