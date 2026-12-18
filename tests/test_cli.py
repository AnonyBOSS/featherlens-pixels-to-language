import subprocess
import sys
import pytest
import json
import os
from pathlib import Path
from types import SimpleNamespace
from src import cli


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "train" in result.stdout
    assert "tune" in result.stdout
    assert "gradcam" in result.stdout
    assert "predict" in result.stdout
    assert "evaluate" in result.stdout
    assert "test" in result.stdout


def test_cli_subcommand_help():
    for subcmd in ("train", "tune", "gradcam", "predict", "evaluate", "test"):
        result = subprocess.run(
            [sys.executable, "-m", "src.cli", subcmd, "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert f"cli.py {subcmd}" in result.stdout


ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('command',['export-classifier','predict','evaluate','gradcam'])
def test_delivery_commands_have_real_help(command):
    result=subprocess.run([sys.executable,'-B','-m','src.cli',command,'--help'],cwd=ROOT,
        capture_output=True,text=True,timeout=40)
    assert result.returncode==0 and 'usage:' in result.stdout


def test_predict_dispatches_to_shared_library(monkeypatch,capsys):
    from src import cli
    classifier=object()
    monkeypatch.setattr('src.evaluation.inference.load_classifier',lambda path,**kwargs:classifier)
    def predict(loaded,path,**kwargs):
        assert loaded is classifier and Path(path)==Path('bird.png') and kwargs=={'top_k':3}
        return {'class_id':7,'class_name':'bird'}
    monkeypatch.setattr('src.evaluation.inference.predict_image',predict)
    assert cli.main(['predict','--bundle','bundle.json','--image','bird.png','--top-k','3'])==0
    assert json.loads(capsys.readouterr().out)['class_id']==7


def test_evaluate_test_flag_is_required_before_loading_models(monkeypatch,capsys):
    from src import cli
    monkeypatch.setattr('src.evaluation.inference.load_classifier',lambda *a,**k:pytest.fail('model must not load'))
    assert cli.main(['evaluate','--bundle','missing.json','--prepared-dir','prepared',
        '--partition','test','--output-dir','report'])==1
    assert 'official' in capsys.readouterr().err.lower()


def test_evaluate_forwards_canonical_partition_and_options(monkeypatch,tmp_path,capsys):
    from src import cli
    classifier=object()
    monkeypatch.setattr('src.evaluation.inference.load_classifier',lambda *a,**k:classifier)
    def evaluate(loaded,path,**kwargs):
        assert loaded is classifier and Path(path)==Path('prepared')
        assert kwargs=={'partition':'val','batch_size':8,'num_workers':0,'allow_test':False,'output_dir':tmp_path/'evaluation'}
        return {'status':'completed','partition':'val','num_samples':1200,'top1_accuracy':.9}
    monkeypatch.setattr('src.evaluation.inference.evaluate_classifier',evaluate)
    assert cli.main(['evaluate','--bundle','bundle.json','--prepared-dir','prepared','--output-dir',str(tmp_path/'evaluation')])==0
    assert json.loads(capsys.readouterr().out)['num_samples']==1200


def test_delivery_runtime_preserves_measured_cuda_numerical_profile(monkeypatch):
    import torch
    from src import cli
    previous = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)
        cli._delivery_runtime()
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous[0])
        torch.use_deterministic_algorithms(previous[1], warn_only=previous[2])
        torch.backends.cudnn.benchmark = previous[3]
        torch.backends.cudnn.deterministic = previous[4]
        torch.backends.cudnn.allow_tf32 = previous[5]
        torch.backends.cuda.matmul.allow_tf32 = previous[6]


def _run_training_cli(*args):
    environment = os.environ.copy()
    environment['OMP_NUM_THREADS'] = environment['MKL_NUM_THREADS'] = '2'
    return subprocess.run([sys.executable, '-m', 'src.cli', *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, env=environment, timeout=45)


def test_module_help_exits_successfully_without_data_or_weights():
    result = _run_training_cli('train', '--help')
    assert result.returncode == 0
    assert '--prepared-dir' in result.stdout
    assert '--tracking' in result.stdout


@pytest.mark.parametrize('args', [[], ['train'], ['train', '--task', 'detection']])
def test_parser_errors_exit_nonzero(args):
    result = _run_training_cli(*args)
    assert result.returncode == 2
    assert 'error' in result.stderr.lower()


def test_invalid_json_config_exits_cleanly_without_fetch(tmp_path):
    config = tmp_path / 'invalid.json'
    config.write_text(json.dumps({'architecture': 'missing'}))
    result = _run_training_cli('train', '--task', 'classification', '--config', config,
                               '--prepared-dir', tmp_path / 'absent', '--run-dir', tmp_path / 'run', '--device', 'cpu', '--tracking', 'json')
    assert result.returncode == 1
    assert 'architecture' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not (tmp_path / 'run').exists()


def test_cli_invokes_shared_entry_point_and_returns_summary(monkeypatch, tmp_path, capsys):
    from src import cli as module
    def training(prepared_dir, run_dir, config, **kwargs):
        assert Path(prepared_dir) == tmp_path / 'prepared'
        assert Path(run_dir) == tmp_path / 'run'
        assert config == {'amp': 'off'}
        assert kwargs == {'device': 'cpu', 'tracking': 'json', 'resume': True}
        return {'status': 'completed', 'optimizer_updates': 3}
    monkeypatch.setattr('src.training.experiment.run_training', training)
    config = tmp_path / 'config.json'
    config.write_text('{"amp":"off"}')
    assert module.main(['train', '--task', 'classification', '--config', str(config),
                        '--prepared-dir', str(tmp_path / 'prepared'), '--run-dir', str(tmp_path / 'run'),
                        '--device', 'cpu', '--tracking', 'json', '--resume']) == 0
    assert json.loads(capsys.readouterr().out)['optimizer_updates'] == 3


def test_cli_forwards_initial_checkpoint_to_shared_controller(monkeypatch, tmp_path, capsys):
    from src import cli as module
    received = {}
    def training(prepared_dir, run_dir, config, **kwargs):
        received.update(kwargs)
        return {'status': 'completed'}
    monkeypatch.setattr('src.training.experiment.run_training', training)
    config = tmp_path / 'config.json'
    config.write_text('{}')
    parent = tmp_path / 'parent.pt'
    assert module.main(['train', '--task', 'classification', '--config', str(config),
                        '--prepared-dir', str(tmp_path / 'prepared'), '--run-dir', str(tmp_path / 'run'),
                        '--device', 'cpu', '--tracking', 'json', '--initial-checkpoint', str(parent)]) == 0
    assert received['initial_checkpoint'] == parent
    assert received['resume'] is False


def test_cli_rejects_initial_checkpoint_with_resume_before_reading_config(tmp_path):
    result = _run_training_cli('train', '--task', 'classification', '--config', tmp_path / 'missing.json',
                               '--prepared-dir', tmp_path / 'prepared', '--run-dir', tmp_path / 'run',
                               '--initial-checkpoint', tmp_path / 'parent.pt', '--resume')
    assert result.returncode == 2
    assert 'not allowed with argument' in result.stderr


@pytest.mark.parametrize("command,extra", [
    ("predict", ["--image", "bird.png"]), ("evaluate", []), ("gradcam", []),
])
def test_cli_rejects_ambiguous_checkpoint_and_bundle(command, extra, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--checkpoint", "scratch.pt", "--bundle", "bundle", *extra])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["evaluate", "test"])
@pytest.mark.parametrize("bundle", [False, True])
def test_official_test_requires_opt_in_before_loading(command, bundle, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("No model or source may be opened before official-test opt-in")
    monkeypatch.setattr(cli, "_cmd_bundle", forbidden)
    monkeypatch.setattr(cli, "_cmd_evaluate", forbidden)
    args = [command, "--split", "test"]
    if bundle:
        args += ["--bundle", "classifier", "--prepared-dir", "prepared", "--output-dir", "report"]
    assert cli.main(args) == 1
    assert "--allow-official-test" in capsys.readouterr().err


def test_bundle_and_legacy_checkpoint_prediction_dispatch(monkeypatch, capsys):
    def bundle(args):
        assert args.bundle == Path("classifier")
        assert args.checkpoint is None
        assert args.image == Path("bird.png")
        assert args.top_k == 3
        return {"class_id": 7, "class_name": "Bird 7"}

    def scratch(args):
        assert args.checkpoint == Path("scratch.pt")
        assert args.bundle is None
        print("Prediction: Bird 9 (Class ID: 9)")

    monkeypatch.setattr(cli, "_cmd_bundle", bundle)
    monkeypatch.setattr(cli, "_cmd_predict", scratch)
    assert cli.main(["predict", "--bundle", "classifier", "--image", "bird.png", "--top-k", "3"]) == 0
    assert json.loads(capsys.readouterr().out) == {"class_id": 7, "class_name": "Bird 7"}
    assert cli.main(["predict", "--checkpoint", "scratch.pt", "--image", "bird.png"]) == 0
    assert "Class ID: 9" in capsys.readouterr().out


def test_pretrained_initial_checkpoint_is_forwarded(monkeypatch, tmp_path, capsys):
    config = tmp_path / "pretrained.json"
    config.write_text("{}", encoding="utf-8")

    def training(prepared, run, values, **options):
        assert prepared == Path("prepared") and run == Path("run")
        assert values == {}
        assert options == {"device": "cpu", "resume": False, "tracking": "json",
                           "initial_checkpoint": Path("initial.pt")}
        return {"status": "completed"}

    monkeypatch.setattr("src.training.experiment.run_training", training)
    assert cli.main(["train", "--config", str(config), "--prepared-dir", "prepared",
                     "--run-dir", "run", "--initial-checkpoint", "initial.pt",
                     "--device", "cpu", "--tracking", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "completed"}


def test_public_pretrained_imports_share_updated_config_and_fit():
    import src.training as package
    from src.training import scratch_trainer, trainer

    phase = trainer.Phase("partial", 1, 0.01, backbone_lr=0.001)
    config = trainer.TrainConfig(phases=(phase,), weights=None, selection_metric="val_macro_f1",
                                 label_smoothing=0.1, color_jitter=0.2, mixup_alpha=0.2)
    assert package.TrainConfig is trainer.TrainConfig
    assert package.Phase is trainer.Phase
    assert package.fit is trainer.fit
    assert package.TrainConfig.from_dict(config.to_dict()) == config
    assert trainer.TrainingConfig is scratch_trainer.TrainingConfig
    assert trainer.train_classification is scratch_trainer.train_classification


class _RecordingTask:
    """Minimal TaskHandler used to observe CLI dispatch."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def train(self, args):
        self.calls.append(("train", args))
        return 0

    def evaluate(self, args):
        self.calls.append(("evaluate", args))
        return 0

    def predict(self, args):
        self.calls.append(("predict", args))
        return 0


@pytest.fixture
def task_registry(monkeypatch):
    from src import cli_tasks

    cli_tasks.clear_registry()
    monkeypatch.setattr(cli, "discover_tasks", lambda: [])
    try:
        yield cli_tasks
    finally:
        cli_tasks.clear_registry()


def test_register_task_normalizes_names_and_lists_sorted(task_registry):
    caption = _RecordingTask("caption")
    colorization = _RecordingTask("colorization")

    task_registry.register_task("  CaPtIoN  ", caption)
    task_registry.register_task("colorization", colorization)

    assert task_registry.list_tasks() == ["caption", "colorization"]
    assert task_registry.get_task(" CAPTION ") is caption


def test_register_task_rejects_duplicates_unless_overwrite(task_registry):
    first = _RecordingTask("caption")
    second = _RecordingTask("caption")

    task_registry.register_task("caption", first)
    with pytest.raises(ValueError, match="already registered"):
        task_registry.register_task("CAPTION", second)

    task_registry.register_task("caption", second, overwrite=True)
    assert task_registry.get_task("caption") is second


@pytest.mark.parametrize("name", ["", "   "])
def test_register_task_rejects_empty_names(task_registry, name):
    with pytest.raises(ValueError):
        task_registry.register_task(name, _RecordingTask("dummy"))


def test_register_task_rejects_non_string_names_and_invalid_handlers(task_registry):
    with pytest.raises(TypeError):
        task_registry.register_task(123, _RecordingTask("dummy"))

    with pytest.raises(TypeError, match="TaskHandler"):
        task_registry.register_task("caption", object())


def test_get_task_missing_lists_registered_tasks(task_registry):
    task_registry.register_task("caption", _RecordingTask("caption"))

    with pytest.raises(KeyError) as error:
        task_registry.get_task("colorization")

    message = str(error.value)
    assert "colorization" in message
    assert "caption" in message


def test_unregister_and_clear_registry(task_registry):
    task_registry.register_task("caption", _RecordingTask("caption"))
    task_registry.register_task("colorization", _RecordingTask("colorization"))

    task_registry.unregister_task(" CAPTION ")
    assert task_registry.list_tasks() == ["colorization"]
    with pytest.raises(KeyError):
        task_registry.get_task("caption")

    task_registry.clear_registry()
    assert task_registry.list_tasks() == []


def test_unregister_unknown_task_raises_keyerror(task_registry):
    with pytest.raises(KeyError):
        task_registry.unregister_task("missing")


def test_enforce_official_test_guard():
    from src.cli_tasks import enforce_official_test_guard

    enforce_official_test_guard("val", False)
    enforce_official_test_guard("test", True)
    with pytest.raises(ValueError, match="--allow-official-test"):
        enforce_official_test_guard("test", False)
    with pytest.raises(ValueError, match="--allow-official-test"):
        enforce_official_test_guard(" TEST ", False)


def test_discover_tasks_ignores_absent_optional_modules(task_registry, monkeypatch):
    imported = []

    def missing(module_name):
        imported.append(module_name)
        raise ModuleNotFoundError(
            f"No module named '{module_name}'", name=module_name
        )

    monkeypatch.setattr(
        task_registry, "importlib", SimpleNamespace(import_module=missing)
    )
    assert task_registry.discover_tasks() == []
    assert imported == ["src.cli_tasks.colorization", "src.cli_tasks.caption"]


def test_discover_tasks_imports_present_optional_module(task_registry, monkeypatch):
    handler = _RecordingTask("colorization")

    def fake_import(module_name):
        if module_name == "src.cli_tasks.colorization":
            task_registry.register_task("colorization", handler)
            return SimpleNamespace(__name__=module_name)
        raise ModuleNotFoundError(
            f"No module named '{module_name}'", name=module_name
        )

    monkeypatch.setattr(
        task_registry, "importlib", SimpleNamespace(import_module=fake_import)
    )
    assert task_registry.discover_tasks() == ["colorization"]
    assert task_registry.get_task("colorization") is handler


def test_discover_tasks_propagates_errors_from_existing_module(
    task_registry, monkeypatch
):
    def broken(module_name):
        raise ModuleNotFoundError(
            "No module named 'missing_dependency'", name="missing_dependency"
        )

    monkeypatch.setattr(
        task_registry, "importlib", SimpleNamespace(import_module=broken)
    )
    with pytest.raises(ModuleNotFoundError, match="missing_dependency"):
        task_registry.discover_tasks()


def test_discover_tasks_handles_bare_missing_module_message(
    task_registry, monkeypatch
):
    def missing(module_name):
        raise ModuleNotFoundError(f"No module named '{module_name}'")

    monkeypatch.setattr(
        task_registry, "importlib", SimpleNamespace(import_module=missing)
    )
    assert task_registry.discover_tasks() == []


def test_cli_dispatches_train_to_registered_task(task_registry):
    handler = _RecordingTask("colorization")
    task_registry.register_task("colorization", handler)

    assert cli.main([
        "train", "--task", "colorization",
        "--config", "configs/colorization.yaml",
        "--prepared-dir", "preparation",
        "--run-dir", "outputs/color_run",
    ]) == 0

    action, args = handler.calls[0]
    assert action == "train"
    assert args.task == "colorization"
    assert args.config == Path("configs/colorization.yaml")
    assert args.prepared_dir == Path("preparation")
    assert args.run_dir == Path("outputs/color_run")


def test_cli_dispatches_evaluate_with_beam_size(task_registry):
    handler = _RecordingTask("caption")
    task_registry.register_task("caption", handler)

    assert cli.main([
        "evaluate", "--task", "caption",
        "--checkpoint", "best.pt",
        "--prepared-dir", "preparation",
        "--partition", "val",
        "--beam-size", "3",
    ]) == 0

    action, args = handler.calls[0]
    assert action == "evaluate"
    assert args.checkpoint == Path("best.pt")
    assert args.prepared_dir == Path("preparation")
    assert args.split == "val"
    assert args.beam_size == 3


def test_cli_dispatches_predict_output_path(task_registry):
    handler = _RecordingTask("colorization")
    task_registry.register_task("colorization", handler)

    assert cli.main([
        "predict", "--task", "colorization",
        "--checkpoint", "best.pt",
        "--image", "bird.jpg",
        "--output", "out.png",
    ]) == 0

    action, args = handler.calls[0]
    assert action == "predict"
    assert args.checkpoint == Path("best.pt")
    assert args.image == Path("bird.jpg")
    assert args.output == Path("out.png")


def test_cli_dispatches_predict_with_beam_size(task_registry):
    handler = _RecordingTask("caption")
    task_registry.register_task("caption", handler)

    assert cli.main([
        "predict", "--task", "caption",
        "--checkpoint", "best.pt",
        "--image", "bird.jpg",
        "--beam-size", "3",
    ]) == 0

    action, args = handler.calls[0]
    assert action == "predict"
    assert args.beam_size == 3
    assert args.length_penalty is None


@pytest.mark.parametrize("command", ["evaluate", "predict"])
def test_cli_dispatches_caption_length_penalty(task_registry, command):
    handler = _RecordingTask("caption")
    task_registry.register_task("caption", handler)
    extra = ["--image", "bird.jpg"] if command == "predict" else ["--partition", "val"]

    assert cli.main([command, "--task", "caption", "--checkpoint", "best.pt", *extra,
                     "--length-penalty", "0.0"]) == 0

    action, args = handler.calls[0]
    assert action == command
    assert args.length_penalty == 0.0


@pytest.mark.parametrize("command", ["evaluate", "test"])
def test_m2_official_test_guard_blocks_before_handler(
    task_registry, capsys, command
):
    handler = _RecordingTask("caption")
    task_registry.register_task("caption", handler)
    base = [
        command, "--task", "caption",
        "--checkpoint", "best.pt",
        "--prepared-dir", "preparation",
        "--partition", "test",
    ]

    assert cli.main(base) == 1
    assert handler.calls == []
    assert "--allow-official-test" in capsys.readouterr().err

    assert cli.main([*base, "--allow-official-test"]) == 0
    assert len(handler.calls) == 1


def test_cli_unknown_task_returns_one_with_available_names(task_registry, capsys):
    task_registry.register_task("caption", _RecordingTask("caption"))

    assert cli.main([
        "evaluate", "--task", "nonexistent", "--prepared-dir", "preparation",
    ]) == 1

    error = capsys.readouterr().err
    assert "nonexistent" in error
    assert "classification" in error
    assert "caption" in error


def test_cli_invokes_discovered_handler_argument_hook(task_registry, monkeypatch):
    class _RegisteringTask(_RecordingTask):
        def register_arguments(self, parser):
            parser.add_argument("--colorization-scale", type=int, default=2)

    handler = _RegisteringTask("colorization")
    task_registry.register_task("colorization", handler)
    monkeypatch.setattr(cli, "discover_tasks", lambda: ["colorization"])

    assert cli.main([
        "predict", "--task", "colorization",
        "--checkpoint", "best.pt",
        "--image", "bird.jpg",
        "--colorization-scale", "4",
    ]) == 0

    assert handler.calls[0][1].colorization_scale == 4


def test_cli_registered_handler_none_and_nonzero_return_codes(task_registry):
    class _CustomReturnTask(_RecordingTask):
        def evaluate(self, args):
            self.calls.append(("evaluate", args))
            return None

        def predict(self, args):
            self.calls.append(("predict", args))
            return 7

    handler = _CustomReturnTask("caption")
    task_registry.register_task("caption", handler)

    assert cli.main([
        "evaluate", "--task", "caption", "--partition", "val",
    ]) == 0
    assert cli.main([
        "predict", "--task", "caption", "--image", "bird.jpg",
    ]) == 7
