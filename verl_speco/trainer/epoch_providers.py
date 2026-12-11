# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Feature acquisition effects for epoch executors, with no scheduling policy."""

import asyncio


class OnlineEpochReferences:
    def __init__(self, pool, dataset, contract, run_id, *, concurrency=8):
        self.pool, self.dataset, self.contract, self.run_id = (
            pool,
            dataset,
            contract,
            run_id,
        )
        self.concurrency = concurrency
        self.responses = []
        self.entries = {}
        self.indices = {
            entry["sample_id"]: i for i, entry in enumerate(dataset.entries)
        }

    async def acquire(self, samples, epoch):
        import torch

        from verl_speco.producer.input_reader import TokenizedRequest
        from verl_speco.trainer.standalone_data import ReadyEntry
        from verl_speco.transport.drafter_sample_protocol import (
            PROTOCOL_SCHEMA_VERSION,
            SampleMetadata,
            make_reference_tag,
            make_sample_key,
        )

        await self.pool.start()

        async def fetch(sample):
            values = sample["request"]
            sequence = epoch * len(self.dataset) + self.indices[sample["sample_id"]]
            request = TokenizedRequest(
                sequence_no=sequence,
                sample_id=sample["sample_id"],
                **{
                    key: torch.tensor(
                        values[key],
                        dtype=torch.float32 if key == "loss_mask" else torch.long,
                    )
                    for key in (
                        "input_ids",
                        "loss_mask",
                        "position_ids",
                        "feature_positions",
                        "draft_position_ids",
                    )
                },
                source_metadata=values.get("source_metadata", {}),
                vllm_prompt_token_ids=tuple(values["vllm_prompt_token_ids"]),
            )
            response = await self.pool.prefill_reference(request)
            self.responses.append(response)
            meta = SampleMetadata(
                PROTOCOL_SCHEMA_VERSION, self.run_id, sample["sample_id"], sequence
            )
            backend = (
                self.pool.hidden_states_store.backend if response.is_handle else "file"
            )
            tag = make_reference_tag(
                meta,
                path=response.hidden_states_path,
                backend=backend,
                handle=response.handle,
                transfer_params=response.transfer_params,
                request=values,
                feature_contract=self.contract,
            )
            self.entries[sample["sample_id"]] = ReadyEntry(make_sample_key(meta), tag)

        # Bound both task count and endpoint concurrency; wait for siblings on
        # failure so every returned reference is owned and can be released.
        for start in range(0, len(samples), self.concurrency):
            results = await asyncio.gather(
                *(fetch(s) for s in samples[start : start + self.concurrency]),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    def __call__(self, sample, epoch):
        return self.entries[sample["sample_id"]]

    async def release(self):
        from verl_speco.producer.vllm_feature_client import delete_temporary_result

        error = None
        remaining = []
        for response in self.responses:
            try:
                await asyncio.to_thread(delete_temporary_result, response)
            except Exception as exc:  # noqa: BLE001 - try every owned reference before reporting failure
                error = exc
                remaining.append(response)
        self.responses = remaining
        self.entries.clear()
        if error is not None:
            raise error

    async def close(self):
        try:
            await self.release()
        finally:
            await self.pool.close()
