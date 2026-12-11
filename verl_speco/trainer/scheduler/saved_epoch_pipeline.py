# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compatibility imports for the original saved-hidden epoch adapter."""

from verl_speco.trainer.scheduler.epoch_pipeline import (
    EpochReferencePipeline as SavedEpochPipeline,
)
from verl_speco.trainer.scheduler.epoch_pipeline import (
    configure_epoch_pipeline as configure_saved_epoch_pipeline,
)

__all__ = ["SavedEpochPipeline", "configure_saved_epoch_pipeline"]
