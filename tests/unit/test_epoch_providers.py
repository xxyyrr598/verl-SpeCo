# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import asyncio
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from test_standalone_batch_prepare import _contract

from verl_speco.trainer.epoch_providers import OnlineEpochReferences


def test_online_tokens_are_reused_and_owned_refs_released_on_partial_failure(
    monkeypatch,
):
    from verl_speco.producer import vllm_feature_client as client

    released, received = [], []
    monkeypatch.setattr(
        client,
        "delete_temporary_result",
        lambda response: released.append(response.reference),
    )

    async def start():
        pass

    async def prefill(request):
        received.append((request.sample_id, request.prompt_token_ids))
        if request.sample_id == "b":
            raise RuntimeError("server failed")
        return SimpleNamespace(
            reference="/tmp/a.safetensors",
            hidden_states_path="/tmp/a.safetensors",
            is_handle=False,
            handle=None,
            transfer_params={},
        )

    values = {
        "input_ids": [1, 2, 3],
        "loss_mask": [0, 1, 1],
        "position_ids": [0, 1, 2],
        "feature_positions": [0, 1, 2],
        "draft_position_ids": [1, 2, 3],
        "vllm_prompt_token_ids": [1, 2, 3],
        "source_metadata": {},
    }
    samples = [{"sample_id": name, "request": values} for name in ("a", "b")]
    dataset = SimpleNamespace(entries=[{"sample_id": "a"}, {"sample_id": "b"}])

    class Dataset:
        entries = dataset.entries

        def __len__(self):
            return 2

    contract = asdict(_contract())
    contract["dtype"] = str(contract["dtype"])
    provider = OnlineEpochReferences(
        SimpleNamespace(start=start, prefill_reference=prefill),
        Dataset(),
        contract,
        "run",
        concurrency=2,
    )

    async def run():
        try:
            with pytest.raises(RuntimeError, match="server failed"):
                await provider.acquire(samples, 0)
        finally:
            await provider.release()

    asyncio.run(run())
    assert sorted(received) == [("a", [1, 2, 3]), ("b", [1, 2, 3])]
    assert released == ["/tmp/a.safetensors"]
    assert not provider.responses and not provider.entries
