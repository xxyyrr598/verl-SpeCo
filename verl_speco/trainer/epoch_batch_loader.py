# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Bridge epoch assignments to the existing reference preparation and loss path."""

from dataclasses import replace

from verl_speco.data.epoch_batching import EpochBatchPlanner, epoch_context_limit


class EpochBatchLoader:
    """Plan using the packer's block alignment and prepare one replica's batch.

    reference_for_sample(sample, epoch) returns the ReadyEntry for an already
    available feature. Online callers resolve generated references; offline
    callers resolve persistent files. This adapter never owns or releases leases.
    Returned tensors go directly to trainer.training_step_from_batch as before.
    """

    def __init__(self, dataset, config, store, *, num_replicas, block_size):
        self.dataset, self.store = dataset, store
        self.block_size = block_size
        self.config = replace(config, alignment=block_size)
        self.planner = EpochBatchPlanner(
            dataset.lengths,
            self.config,
            num_replicas=num_replicas,
            dataset_fingerprint=dataset.fingerprint,
        )

    def prepare_batch(
        self,
        plan,
        replica_rank,
        reference_for_sample,
        *,
        pin_memory=True,
        streaming=False,
        executor=None,
    ):
        samples = [self.dataset[index] for index in plan.assignments[replica_rank]]
        from verl_speco.trainer.standalone_data import ReadyEntry

        entries = [reference_for_sample(sample, plan.epoch) for sample in samples]
        entries = [
            ReadyEntry(
                e.key,
                {**e.tag, "epoch_context_limit": epoch_context_limit(self.config)},
            )
            for e in entries
        ]
        # Keep the exact prepared window; applying another max_window here would
        # invalidate both token budgets and the anchor distribution.
        return self.store.prepare_batch(
            entries,
            max_window=None,
            packing=True,
            block_size=self.block_size,
            max_packed_len=self.config.max_packed_tokens,
            pin_memory=pin_memory,
            streaming=streaming,
            executor=executor,
        )
