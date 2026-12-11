# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Standalone epoch scheduling. Executors perform effects; only this owns progress."""

import hashlib
import json
from dataclasses import asdict, dataclass


def epoch_checkpoint_due(interval, progress):
    """Checkpoint on the completed last global batch of every N-th epoch."""
    return bool(
        interval > 0
        and progress
        and progress["epoch"] % interval == 0
        and progress["epoch_batch"] == progress["epoch_batches"]
    )


@dataclass(frozen=True)
class EpochExecutionPlan:
    batch: object
    optimizer_step: int
    save_checkpoint: bool
    epoch_batches: int = 0
    dropped_samples: int = 0


class StandaloneEpochScheduler:
    def __init__(
        self, planner, *, save_interval=0, save_final=True, save_interval_epochs=0
    ):
        self.planner = planner
        self.save_interval = save_interval
        self.save_final = save_final
        self.save_interval_epochs = save_interval_epochs
        self.total_steps = planner.total_optimizer_steps()
        self.epoch = 0
        self.batch_index = 0
        self.optimizer_step = 0
        self._plan = None
        self._pending = None
        self.identity = hashlib.sha256(
            json.dumps(
                {
                    "planner": planner.version,
                    "dataset": planner.dataset_fingerprint,
                    "config": asdict(planner.config),
                    "replicas": planner.num_replicas,
                    "total_steps": self.total_steps,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def state_after(self, plan):
        if plan is not self._pending:
            raise ValueError("State snapshot requires the pending plan")
        return {
            "identity": self.identity,
            "epoch": plan.batch.epoch,
            "batch_index": plan.batch.batch_index + 1,
            "optimizer_step": plan.optimizer_step,
            "epoch_fingerprint": self._plan.fingerprint,
        }

    def restore(self, state, *, optimizer_step):
        if state.get("identity") != self.identity:
            raise ValueError("Epoch checkpoint dataset/config/topology changed")
        epoch, batch = state["epoch"], state["batch_index"]
        plan = self.planner.plan_epoch(epoch)
        if plan.fingerprint != state.get("epoch_fingerprint") or not 0 <= batch <= len(
            plan.batches
        ):
            raise ValueError("Epoch checkpoint plan/cursor changed")
        completed = (
            sum(len(self.planner.plan_epoch(e).batches) for e in range(epoch)) + batch
        )
        if completed != optimizer_step or state.get("optimizer_step") != optimizer_step:
            raise ValueError("Epoch checkpoint optimizer and cursor disagree")
        self.epoch, self.batch_index, self.optimizer_step = epoch, batch, optimizer_step
        self._plan, self._pending = plan, None

    def next_plan(self):
        if self._pending is not None:
            return self._pending
        while self.epoch < self.planner.config.num_epochs:
            if self._plan is None:
                self._plan = self.planner.plan_epoch(self.epoch)
            if self.batch_index == len(self._plan.batches):
                self.epoch += 1
                self.batch_index = 0
                self._plan = None
                continue
            step = self.optimizer_step + 1
            save = bool(self.save_interval and step % self.save_interval == 0)
            save = save or epoch_checkpoint_due(
                self.save_interval_epochs,
                {
                    "epoch": self.epoch + 1,
                    "epoch_batch": self.batch_index + 1,
                    "epoch_batches": len(self._plan.batches),
                },
            )
            save = save or (self.save_final and step == self.total_steps)
            self._pending = EpochExecutionPlan(
                self._plan.batches[self.batch_index],
                step,
                save,
                len(self._plan.batches),
                len(self._plan.dropped_indices),
            )
            return self._pending
        return None

    def complete(self, plan):
        if plan is not self._pending:
            raise ValueError("Completion does not match the outstanding epoch plan")
        self.optimizer_step = plan.optimizer_step
        self.batch_index += 1
        self._pending = None

    async def run(self, executor):
        initial_step = self.optimizer_step
        while (plan := self.next_plan()) is not None:
            await executor.execute(plan)
            self.complete(plan)
        return {
            "successful_steps": self.optimizer_step - initial_step,
            "optimizer_steps_total": self.optimizer_step,
            "epochs_completed": self.epoch,
            "total_optimizer_steps": self.total_steps,
        }
