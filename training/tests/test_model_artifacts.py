import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from whispernow_training.model import export
from whispernow_training.model.config import TrainConfig


@pytest.fixture
def llama_tools(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")

    def run(command, **options):
        if "--outfile" in command:
            Path(command[command.index("--outfile") + 1]).write_bytes(b"bf16")
        else:
            assert Path(command[1]).read_bytes() == b"bf16"
            Path(command[2]).write_bytes(b"quantized")

    monkeypatch.setattr(export, "binary", str)
    monkeypatch.setattr(export.subprocess, "run", run)
    return run


def test_quant_only_export_preserves_a_preexisting_bf16(tmp_path, llama_tools):
    bf16 = export.gguf_path(tmp_path, "BF16")
    bf16.parent.mkdir()
    bf16.write_bytes(b"bf16")

    assert export.export(tmp_path, ["Q8_0"]) == [export.gguf_path(tmp_path, "Q8_0")]
    assert bf16.read_bytes() == b"bf16"


@pytest.mark.parametrize("quants", [["Q8_0"], ["Q8_0", "BF16"]])
def test_new_export_keeps_only_requested_files(tmp_path, llama_tools, quants):
    outputs = [export.gguf_path(tmp_path, quant) for quant in quants]

    assert export.export(tmp_path, quants) == outputs
    assert sorted((tmp_path / "gguf").iterdir()) == sorted(outputs)


def test_failed_quantization_leaves_no_partial_artifact(tmp_path, monkeypatch, llama_tools):
    def fail_after_writing(command, **options):
        llama_tools(command, **options)
        if command[0] == "llama-quantize":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(export.subprocess, "run", fail_after_writing)
    with pytest.raises(subprocess.CalledProcessError):
        export.export(tmp_path, ["Q8_0"])

    assert list((tmp_path / "gguf").iterdir()) == []


@pytest.fixture
def checkpoint(tmp_path):
    marker = tmp_path / "checkpoints" / "checkpoint-1" / "trainer_state.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")
    return marker


@pytest.fixture
def run_training(tmp_path, monkeypatch, checkpoint):
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    from whispernow_training.model import train

    def save_model(path):
        path.mkdir()
        (path / "config.json").write_text("{}")

    model = SimpleNamespace(parameters=lambda: (), generation_config=SimpleNamespace(), save_pretrained=save_model)
    tokenizer = SimpleNamespace(
        eos_token_id=1, pad_token_id=0,
        save_pretrained=lambda path: (path / "tokenizer.json").write_text("{}"),
    )
    monkeypatch.setattr(train, "load_model", lambda *args: model)
    monkeypatch.setattr(train, "load_tokenizer", lambda *args: tokenizer)
    monkeypatch.setattr(train, "load_rows", lambda *args: [{}])
    monkeypatch.setattr(train, "load_split", lambda *args: [{}])
    monkeypatch.setattr(train, "SFTConfig", dict)
    monkeypatch.setattr(train.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(train.torch.cuda, "max_memory_allocated", lambda: 0)
    config = TrainConfig(base_model="base-model", max_steps=3)

    def run(step, grad_norm):
        logs = {"step": step, "grad_norm": grad_norm, "eval_loss": 1.0}
        state = SimpleNamespace(global_step=step, max_steps=config.max_steps, log_history=[logs])

        def trainer(model, callbacks, **options):
            def train_steps(resume_from_checkpoint):
                assert resume_from_checkpoint == str(checkpoint.parent)
                control = SimpleNamespace(should_training_stop=False)
                for callback in callbacks:
                    callback.on_log(None, state, control, logs=logs)

            return SimpleNamespace(model=model, state=state, train=train_steps)

        monkeypatch.setattr(train, "SFTTrainer", trainer)
        return train.train(config, tmp_path)

    return run


@pytest.mark.parametrize(("step", "grad_norm"), [(2, 1.0), (2, float("inf")), (3, float("inf"))])
def test_incomplete_or_nonfinite_training_keeps_the_checkpoint(run_training, checkpoint, step, grad_norm):
    run_training(step, grad_norm)

    assert checkpoint.is_file()


def test_failed_summary_write_keeps_the_checkpoint(tmp_path, run_training, checkpoint):
    summary = tmp_path / "train.json"
    summary.mkdir()

    with pytest.raises(OSError) as failure:
        run_training(3, 1.0)

    assert failure.value.filename == str(summary)
    assert checkpoint.is_file()


def test_successful_training_saves_the_summary_and_removes_the_checkpoint(tmp_path, run_training):
    run_training(3, 1.0)

    assert (tmp_path / "train.json").is_file()
    assert not (tmp_path / "checkpoints").exists()
