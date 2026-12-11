# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Persistent saved-reference lookup, including early v2 metadata directories."""

import json
from pathlib import Path

from verl_speco.data.prepare import _digest
from verl_speco.trainer.standalone_data import ReadyEntry
from verl_speco.transport.drafter_sample_protocol import (
    PROTOCOL_SCHEMA_VERSION,
    SampleMetadata,
    make_reference_tag,
    make_sample_key,
)


class SavedEpochReferences:
    def __init__(self, root, dataset, contract, run_id):
        self.root, self.dataset, self.contract, self.run_id = (
            Path(root),
            dataset,
            contract,
            run_id,
        )
        self.indices = {
            entry["sample_id"]: i for i, entry in enumerate(dataset.entries)
        }
        self.offsets = None

    def __call__(self, sample, epoch):
        path = self.root / sample["path"]
        if "feature_size" in sample:
            stat = path.stat()
            if (
                stat.st_size != sample["feature_size"]
                or stat.st_mtime_ns != sample["feature_mtime_ns"]
            ):
                raise ValueError("Saved hidden feature changed after preparation")
        request = sample.get("request")
        if request is None:
            # Early v2 saved indices referenced the source manifest instead of
            # duplicating token requests. Build byte offsets once, never tokenize.
            manifest = self.root / "manifest.jsonl"
            if self.offsets is None:
                self.offsets = []
                with manifest.open("rb") as stream:
                    offset = 0
                    for line in stream:
                        self.offsets.append(offset)
                        offset += len(line)
            with manifest.open("rb") as stream:
                stream.seek(self.offsets[sample["manifest_line"] - 1])
                row = json.loads(stream.readline())
            request = row["request"]
            if (
                row["sample_id"] != sample["sample_id"]
                or _digest(request) != sample["request_sha256"]
            ):
                raise ValueError("Saved manifest changed after preparation")
        meta = SampleMetadata(
            PROTOCOL_SCHEMA_VERSION,
            self.run_id,
            sample["sample_id"],
            epoch * len(self.dataset) + self.indices[sample["sample_id"]],
        )
        tag = make_reference_tag(
            meta, path=str(path), request=request, feature_contract=self.contract
        )
        return ReadyEntry(make_sample_key(meta), tag)
