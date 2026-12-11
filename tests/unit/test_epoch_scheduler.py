# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import asyncio
import sys
from types import SimpleNamespace

import pytest

from verl_speco.data.epoch_batching import EpochBatchConfig, EpochBatchPlanner
from verl_speco.trainer.scheduler.epoch_scheduler import StandaloneEpochScheduler


def make_scheduler():
    planner = EpochBatchPlanner(
        [8] * 5, EpochBatchConfig(2, 8), num_replicas=2, dataset_fingerprint="dataset"
    )
    return StandaloneEpochScheduler(planner, save_interval=3, save_final=True)


def test_scheduler_owns_epochs_updates_and_checkpoint_policy():
    scheduler = make_scheduler()
    seen = []

    async def execute(plan):
        seen.append(
            (
                plan.batch.epoch,
                plan.batch.batch_index,
                plan.optimizer_step,
                plan.save_checkpoint,
            )
        )

    result = asyncio.run(scheduler.run(SimpleNamespace(execute=execute)))
    assert result["epochs_completed"] == 2
    assert result["successful_steps"] == result["total_optimizer_steps"] == 4
    assert seen == [
        (0, 0, 1, False),
        (0, 1, 2, False),
        (1, 0, 3, True),
        (1, 1, 4, True),
    ]
    assert scheduler.next_plan() is None


def test_failure_keeps_identical_pending_plan():
    scheduler = make_scheduler()
    first = scheduler.next_plan()

    async def fail(plan):
        raise RuntimeError("I/O error")

    with pytest.raises(RuntimeError, match="I/O"):
        asyncio.run(scheduler.run(SimpleNamespace(execute=fail)))
    assert scheduler.optimizer_step == 0
    assert scheduler.next_plan() is first
    with pytest.raises(ValueError, match="outstanding"):
        scheduler.complete(object())


@pytest.mark.parametrize("completed", [1, 2, 3, 4])
def test_restore_matches_uninterrupted_plan_sequence(completed):
    scheduler = make_scheduler()
    state = None
    for _ in range(completed):
        plan = scheduler.next_plan()
        state = scheduler.state_after(plan)
        scheduler.complete(plan)
    restored = make_scheduler()
    restored.restore(state, optimizer_step=completed)
    while True:
        expected, actual = scheduler.next_plan(), restored.next_plan()
        assert expected == actual
        if actual is None:
            break
        scheduler.complete(expected)
        restored.complete(actual)
    assert restored.optimizer_step == 4


def test_restore_rejects_changed_plan_and_optimizer_cursor():
    scheduler = make_scheduler()
    state = scheduler.state_after(scheduler.next_plan())
    with pytest.raises(ValueError, match="optimizer"):
        make_scheduler().restore(state, optimizer_step=2)
    with pytest.raises(ValueError, match="changed"):
        make_scheduler().restore({**state, "identity": "changed"}, optimizer_step=1)


def test_executor_effect_order_and_failed_training_does_not_save(monkeypatch):
    from verl_speco.trainer.epoch_executor import EpochTrainingExecutor

    calls = []

    async def train(trainer, batch, step, **kwargs):
        calls.append(("train", batch, step))
        return True

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.trainer.draft_training_loop",
        SimpleNamespace(
            _all_ranks_true=lambda value, device: value,
            _reference_training_step_across_ranks=train,
        ),
    )
    loader = SimpleNamespace(
        prepare_batch=lambda *args: calls.append(("load",)) or {"tensor": "batch"}
    )
    executor = EpochTrainingExecutor(
        SimpleNamespace(runtime_device="cpu", reset_training_metrics=lambda: None),
        loader,
        None,
        rank=0,
        save=lambda step: calls.append(("save", step)),
    )
    scheduler = make_scheduler()
    asyncio.run(scheduler.run(executor))
    assert len([c for c in calls if c[0] == "load"]) == 4
    assert [c[2] for c in calls if c[0] == "train"] == [0, 1, 2, 3]
    assert [c[1] for c in calls if c[0] == "save"] == [3, 4]

    async def failed_train(*args, **kwargs):
        return False

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.trainer.draft_training_loop",
        SimpleNamespace(
            _all_ranks_true=lambda value, device: value,
            _reference_training_step_across_ranks=failed_train,
        ),
    )
    calls.clear()
    scheduler = make_scheduler()
    with pytest.raises(RuntimeError, match="training step failed"):
        asyncio.run(scheduler.run(executor))
    assert scheduler.optimizer_step == 0
    assert not any(c[0] == "save" for c in calls)


@pytest.mark.parametrize(
    "step_interval,final,expected", [(0, False, [8]), (4, True, [4, 8, 12])]
)
def test_epoch_checkpoint_cadence_and_mid_epoch_restore(step_interval, final, expected):
    planner = EpochBatchPlanner(
        [8] * 8, EpochBatchConfig(3, 8), num_replicas=2, dataset_fingerprint="same-data"
    )
    scheduler = StandaloneEpochScheduler(
        planner, save_interval=step_interval, save_final=final, save_interval_epochs=2
    )
    saved = []
    for _ in range(6):
        plan = scheduler.next_plan()
        if plan.save_checkpoint:
            saved.append(plan.optimizer_step)
        snapshot = scheduler.state_after(plan)
        scheduler.complete(plan)
    resumed = StandaloneEpochScheduler(
        planner, save_interval=step_interval, save_final=final, save_interval_epochs=2
    )
    resumed.restore(snapshot, optimizer_step=6)
    while (plan := resumed.next_plan()) is not None:
        if plan.save_checkpoint:
            saved.append(plan.optimizer_step)
        resumed.complete(plan)
    assert saved == expected


def test_shared_training_loop_uses_completed_epoch_progress_for_saving():
    import ast
    from pathlib import Path

    from verl_speco.trainer.scheduler.epoch_scheduler import epoch_checkpoint_due

    source = (
        Path(__file__).resolve().parents[2]
        / "verl_speco/trainer/draft_training_loop.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    condition = next(
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "epoch_checkpoint_due"
            for n in ast.walk(node.test)
        )
    )
    code = compile(ast.Expression(condition), str(source), "eval")
    context = {
        "save_interval": 0,
        "optimizer_step": 7,
        "save_interval_epochs": 1,
        "epoch_checkpoint_due": epoch_checkpoint_due,
        "epoch_progress": {"epoch": 1, "epoch_batch": 3, "epoch_batches": 4},
    }
    assert not eval(code, context)
    context["epoch_progress"]["epoch_batch"] = 4
    assert eval(code, context)
    context["save_interval_epochs"] = 0
    assert not eval(code, context)
    context.update(save_interval=7, epoch_progress=None)
    assert eval(code, context)


@pytest.mark.parametrize("interval", [1, -1, True])
def test_epoch_checkpoint_configuration_rejected_outside_epoch_mode(interval):
    from omegaconf import OmegaConf

    from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"drafter": {"training": {"save_interval_epochs": interval}}}
            }
        }
    )
    with pytest.raises(ValueError, match="save_interval_epochs"):
        configure_epoch_pipeline(None, config, [])
