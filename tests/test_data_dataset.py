import pytest
import torch

from dreaming_agent_train.data import Catalog, HarnessSpec, TaskRecord
from dreaming_agent_train.data.dataset import LiveTaskDataset
from dreaming_agent_train.evaluation import evaluation_plan, write_evaluation_plan


def make_record(task_id="a", revision=1, split="train", enabled=True):
    return TaskRecord(
        task_id=task_id,
        revision=revision,
        split=split,
        enabled=enabled,
        task={"name": "catalog_fixture", "prompt": [{"role": "user", "content": "Build."}]},
    )


class NeverTokenize:
    def __call__(self, *args, **kwargs):
        raise AssertionError("Dataset must leave all tokenization to the Gateway")

    apply_chat_template = __call__


def make_dataset(catalog, **overrides):
    config = {
        "dreaming": {
            "run_id": "experiment",
            "seed": 4,
            "slots": 50,
            "harnesses": [{"name": "react", "agent": {"name": "react", "max_steps": 9}}],
        }
    }
    config["dreaming"].update(overrides)
    return LiveTaskDataset(
        [catalog.path.as_uri().replace("file:", "catalog:") + "?split=train"], NeverTokenize(), config
    )


def test_existing_dataset_observes_import_and_resumes_original_slot(tmp_path):
    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([make_record()])
    dataset = make_dataset(catalog)
    before = dataset[0]
    assert isinstance(dataset, torch.utils.data.Dataset)
    assert before["dummy_tensor"].dtype == torch.uint8
    assert "input_ids" not in before  # The pinned verl contract returns raw prompts.
    catalog.import_records([make_record(revision=2, enabled=False), make_record("new")])
    assert dataset[1]["extra_info"]["dreaming"]["task_id"] == "new"
    restored = make_dataset(Catalog(catalog.path))
    restored.resume_dataset_state()
    assert restored[0]["extra_info"] == before["extra_info"]
    assert len(dataset) == 50
    with pytest.raises(IndexError):
        dataset[50]


def test_frozen_evaluation_rows_share_dataset_contract(tmp_path):
    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([make_record("eval", split="eval")])
    agent = {"name": "react", "max_steps": 14}
    rows = evaluation_plan(catalog, [HarnessSpec(name="react", agent=agent)])
    path = tmp_path / "evaluation.jsonl"
    write_evaluation_plan(path, rows)
    dataset = LiveTaskDataset([str(path)], NeverTokenize(), {})
    assert len(dataset) == 1
    assert dataset[0]["tools_kwargs"]["task"]["agent"] == agent
    assert dataset[0]["raw_prompt"] == rows[0]["raw_prompt"]


def test_dictconfig_input_matches_real_verl_constructor(tmp_path):
    from omegaconf import OmegaConf

    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([make_record()])
    config = OmegaConf.create(
        {
            "dreaming": {
                "run_id": "omega",
                "seed": 0,
                "slots": 3,
                "harnesses": [{"name": "react", "agent": {"name": "react"}}],
            }
        }
    )
    dataset = LiveTaskDataset(
        data_files=OmegaConf.create([f"catalog://{catalog.path}?split=train"]),
        tokenizer=NeverTokenize(),
        processor=None,
        config=config,
        max_samples=-1,
    )
    assert dataset[0]["agent_name"] == "react"


def test_async_dataloader_cannot_silently_wrap_but_fresh_resume_can_replay(tmp_path):
    from torchdata.stateful_dataloader import StatefulDataLoader

    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([make_record()])
    dataset = make_dataset(catalog, slots=2)
    loader = StatefulDataLoader(dataset, batch_size=1, num_workers=0, collate_fn=lambda batch: batch)
    cursor = iter(loader)
    original = next(cursor)[0]
    checkpoint = loader.state_dict()
    next(cursor)
    with pytest.raises(StopIteration):
        next(cursor)
    # This is exactly the pinned asynchronous trainer's StopIteration fallback.
    with pytest.raises(RuntimeError, match="virtual slots exhausted"):
        next(iter(loader))
    resumed = make_dataset(catalog, slots=2)
    assert resumed[0]["extra_info"] == original["extra_info"]
    restored_loader = StatefulDataLoader(resumed, batch_size=1, num_workers=0, collate_fn=lambda batch: batch)
    restored_loader.load_state_dict(checkpoint)
    assert next(iter(restored_loader))[0]["index"] == 1


@pytest.mark.upstream
def test_pinned_verl_loader_and_grpo_repeat_preserve_task_harness_groups(tmp_path):
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.utils.dataset.rl_dataset import collate_fn, get_dataset_class

    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([make_record("first"), make_record("second")])
    config = OmegaConf.create(
        {
            "custom_cls": {
                "path": "pkg://dreaming_agent_train.data.dataset",
                "name": "LiveTaskDataset",
            },
            "dreaming": {
                "run_id": "real-verl",
                "seed": 13,
                "slots": 4,
                "harnesses": [
                    {"name": "react", "agent": {"name": "react", "max_steps": 12}},
                    {"name": "mini", "agent": {"name": "mini_swe", "max_steps": 7}},
                ],
            },
        }
    )
    dataset_class = get_dataset_class(config)
    dataset = dataset_class(
        data_files=[f"catalog://{catalog.path}?split=train"],
        tokenizer=NeverTokenize(),
        processor=None,
        config=config,
        max_samples=-1,
    )
    batch = DataProto.from_single_dict(collate_fn([dataset[0], dataset[1]]))
    repeated = batch.repeat(repeat_times=4, interleave=True)
    assert len(repeated) == 8
    for group in range(2):
        rows = repeated.non_tensor_batch["tools_kwargs"][group * 4 : (group + 1) * 4]
        assert all(row == rows[0] for row in rows)
        expected = batch.non_tensor_batch["tools_kwargs"][group]
        assert rows[0] == expected
        assert rows[0]["task"]["metadata"]["dreaming"]["group_id"]
    assert repeated.batch["dummy_tensor"].shape == (8, 1)
    # Each distinct prompt allocation owns its own group, even if task sampling collides.
    groups = [
        item["task"]["metadata"]["dreaming"]["group_id"] for item in batch.non_tensor_batch["tools_kwargs"]
    ]
    assert groups[0] != groups[1]
