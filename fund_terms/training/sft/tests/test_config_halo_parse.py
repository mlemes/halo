"""The SFT config is one Halo can parse: every key it sets names a field of Halo's SFT argument dataclasses.

The static check needs neither torch nor Halo's dependencies: it reads the four files that declare the fields, plus
the names `scripts/training/sft.py` reads off the objects it parses (a field `ModelArguments` inherits from an upstream
base class is in none of those class bodies). The upstream keys (TRL's `SFTConfig`/`ModelConfig`, transformers'
`TrainingArguments`) are listed below because they live outside `halo/configs`; when torch is installed the dynamic
check re-derives every field from the classes themselves, and the last test runs Halo's own parser on the base recipe
and on the two configs `modal_app.py` derives from it.

Run from `fund_terms/training/sft`: `python -m pytest tests/test_config_halo_parse.py -q`.
"""

import ast
import dataclasses
import pathlib
import sys
import types

import pytest
import yaml

HERE = pathlib.Path(__file__).resolve().parents[1]
CONFIG = HERE / "configs" / "nemotron-3.5-lightning-ep8-lora-fund-terms.yaml"
REPO_ROOT = HERE.parents[2]
HALO_CONFIG_FILES = (
    "halo/configs/sft.py",
    "halo/configs/script_arguments.py",
    "halo/configs/parallelism_arguments.py",
    "halo/configs/parser.py",
)
# The module that binds the parsed objects (`args, sft_config, model_config, dist_args = parse_script_args(...)`): an
# attribute it reads off one of them must be a field the parser accepts, whether Halo or an upstream base declares it
# (`model_revision` is TRL's `ModelConfig`, which `ModelArguments` inherits).
HALO_CONFIG_READERS = ("scripts/training/sft.py",)
CONFIG_PARAMETERS = frozenset({"args", "model_config", "training_config", "sft_config", "dist_args", "parallelism_config"})
# `EPBufferBackend` is declared in the expert-parallel config and re-exported by parallelism_config.
EP_BUFFER_BACKEND = "legacy"
EP_BUFFER_BACKEND_FILES = (
    "halo/distributed/parallelism_config.py",
    "halo/distributed/expert_parallel/config.py",
)
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
PREPARED_DATASET = "/data/sft_prepared/hf_dataset"
ATTEMPT_ID = "20261207T101112Z-0123abcd"
# The recipe this config was adapted from: its keys that Halo does not declare are exactly the upstream ones.
REFERENCE_RECIPE = REPO_ROOT / "examples" / "sft" / "nemotron_h" / "nemotron-3.5-lightning-ep8-lora.yaml"
requires_halo_checkout = pytest.mark.skipif(not REFERENCE_RECIPE.is_file(), reason="compares against the Halo checkout")

# Fields the SFT script parses from dataclasses declared outside halo/configs: TRL's SFTConfig (which carries
# transformers' TrainingArguments fields) and TRL's ModelConfig (halo's ModelArguments inherits it).
UPSTREAM_FIELDS = frozenset(
    {
        "model_name_or_path",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "packing",
        "max_length",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "save_steps",
        "eval_strategy",
        "eval_steps",
        "save_total_limit",
        "save_only_model",
        "output_dir",
        "logging_steps",
        "logging_first_step",
        "report_to",
        "remove_unused_columns",
        "dataloader_num_workers",
        "seed",
    }
)


# transformers' TrainingArguments fields the Fund Terms config adds for report_to: trackio; no Halo recipe sets them.
TRACKIO_FIELDS = frozenset({"project", "trackio_space_id", "hub_private_repo", "trackio_static_space_id"})


def config_values():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_keys():
    return set(config_values())


def annotated_field_names(path):
    """Every class-body annotated assignment of a module: a dataclass field, whatever its decorator."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef):
            names.update(
                statement.target.id
                for statement in node.body
                if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
            )
    return names


def read_config_field_names(path):
    """Attributes read off a parameter that carries a parsed config object (`model_config.model_revision`)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in CONFIG_PARAMETERS:
                names.add(node.attr)
    return names


def halo_field_names():
    names = set()
    for relative in HALO_CONFIG_FILES:
        names |= annotated_field_names(REPO_ROOT / relative)
    for relative in HALO_CONFIG_READERS:
        names |= read_config_field_names(REPO_ROOT / relative)
    return names


def ep_buffer_backend_values():
    """The members of Halo's ``EPBufferBackend`` literal, read statically from whichever module declares it."""
    for relative in EP_BUFFER_BACKEND_FILES:
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Subscript):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "EPBufferBackend"
                       for target in node.targets):
                continue
            return {element.value for element in node.value.slice.elts if isinstance(element, ast.Constant)}
    return set()


def test_the_config_parses_as_yaml():
    values = config_values()
    assert values["model_name_or_path"] == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert values["expert_parallel_size"] == 8


@requires_halo_checkout
def test_every_key_is_a_halo_or_upstream_field():
    keys = config_keys()
    known = halo_field_names() | UPSTREAM_FIELDS | TRACKIO_FIELDS
    assert not keys - known, f"unknown for Halo's SFT dataclasses: {sorted(keys - known)}"


@requires_halo_checkout
def test_the_upstream_keys_are_the_reference_recipe_s_own():
    """The allowlist cannot grow quietly: a recipe Halo ships sets those upstream keys and nothing else upstream."""
    recipe = set(yaml.safe_load(REFERENCE_RECIPE.read_text(encoding="utf-8")))
    assert recipe - halo_field_names() <= UPSTREAM_FIELDS, sorted(recipe - halo_field_names() - UPSTREAM_FIELDS)


def test_the_fund_terms_changes_are_in_place():
    values = config_values()
    assert values["dataset"] == [PREPARED_DATASET]
    assert "test_size" not in values                      # the prepared split's validation rows are the eval split
    assert values["seed"] == 42
    # Every evaluation's weights are saved and outlive the rotation that selects the best one after the run.
    assert values["eval_steps"] == 25
    assert values["save_steps"] == values["eval_steps"] == 25
    # ~95 steps at 98,304 tokens: saves at 25/50/75 and the final step, all four kept (Halo's disk check reserves 5).
    assert values["save_total_limit"] == 4
    # The load is pinned, so a moved Hub `main` cannot change the weights under a run.
    assert values["model_revision"] == MODEL_REVISION
    # The single-node long-context trial uses the CUDA-IPC buffer; the value must be one Halo accepts.
    assert values["ep_buffer_backend"] == EP_BUFFER_BACKEND
    assert values["output_dir"] == "/checkpoints/ft-nemotron-sft"
    # Logged to a private Trackio Space with HF_TOKEN; no W&B key is needed.
    assert values["report_to"] == "trackio" and values["hub_private_repo"] is True
    assert values["max_length"] == 98304


@requires_halo_checkout
def test_halo_accepts_the_ep_buffer_backend():
    assert EP_BUFFER_BACKEND in ep_buffer_backend_values(), sorted(ep_buffer_backend_values())


def test_the_declared_fields_with_halo_installed():
    pytest.importorskip("torch")
    trl = pytest.importorskip("trl")
    try:
        from halo.configs.parallelism_arguments import ParallelismArguments
        from halo.configs.script_arguments import ModelArguments
        from halo.configs.sft import SFTScriptArguments
    except ImportError as error:                           # Halo's own dependencies are not installed
        pytest.skip(f"halo is not importable here: {error}")
    declared = set()
    for dataclass_type in (SFTScriptArguments, trl.SFTConfig, ModelArguments, ParallelismArguments):
        declared |= {field.name for field in dataclasses.fields(dataclass_type)}
    unknown = config_keys() - declared
    assert not unknown, f"unknown for the parsed dataclasses: {sorted(unknown)}"


# --- The configs Modal derives (#15) ---------------------------------------
class _StubImage:
    """Enough of ``modal.Image`` for ``modal_app``'s module body: every chain returns something chainable."""

    @classmethod
    def debian_slim(cls, *args, **kwargs):
        return cls()

    @classmethod
    def from_registry(cls, *args, **kwargs):
        return cls()

    def pip_install(self, *packages):
        return self

    def add_local_file(self, *args, **kwargs):
        return self

    def add_local_dir(self, *args, **kwargs):
        return self


def _stub_modal():
    stub = types.ModuleType("modal")

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, *args, **kwargs):
            return lambda function: function

        def local_entrypoint(self, *args, **kwargs):
            return lambda function: function

    class _Named:
        name = "stub"

        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

    stub.App = App
    stub.Image = _StubImage
    stub.Volume = _Named
    stub.Secret = _Named
    return stub


def load_modal_app():
    """``modal_app`` with a stub ``modal`` when the real one is absent: only the config builders are used here."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        import modal  # noqa: F401  (only to know whether the real package is installed)
    except ImportError:
        sys.modules.setdefault("modal", _stub_modal())
    import modal_app

    return modal_app


def derived_configs(tmp_path):
    """The two configs the Modal stages write for the pinned base recipe, without Modal or torch."""
    modal_app = load_modal_app()
    attempt = pathlib.Path(tmp_path) / "_attempts" / "lora-v1" / ATTEMPT_ID
    configs = {
        "memtest": modal_app.memtest_config(CONFIG, PREPARED_DATASET, 32768, 4, attempt / "run"),
        "train": modal_app.train_config(CONFIG, PREPARED_DATASET, 32768, "lora-v1", pathlib.Path(tmp_path) / "lora-v1"),
    }
    return modal_app, configs


def test_the_derived_configs_keep_the_base_and_aim_their_output_dir(tmp_path):
    """Type and value checks on what the stages hand torchrun, with no Halo, torch or Modal installed."""
    modal_app, configs = derived_configs(tmp_path)
    base = config_values()

    for name, config in configs.items():
        assert set(base) <= set(config), f"{name} lost base keys: {sorted(set(base) - set(config))}"
        assert config["model_name_or_path"] == base["model_name_or_path"]
        assert config["model_revision"] == MODEL_REVISION == modal_app.MODEL_REVISION
        assert config["dataset"] == [PREPARED_DATASET]
        assert config["max_length"] == 32768
        assert config["expert_parallel_size"] == base["expert_parallel_size"] == 8
        assert type(config["max_length"]) is int
        assert isinstance(config["output_dir"], str) and config["output_dir"]
        assert isinstance(config["dataset"], list)

    # The memory test measures one width for a few steps, with no evaluation and a single rolling save.
    memtest = configs["memtest"]
    assert memtest["eval_strategy"] == "no"
    assert type(memtest["max_steps"]) is int and memtest["max_steps"] == 4
    assert memtest["save_total_limit"] == 1 and memtest["report_to"] == "none"
    assert memtest["enable_efficiency_metrics"] is True
    assert memtest["output_dir"] == str(pathlib.Path(tmp_path) / "_attempts" / "lora-v1" / ATTEMPT_ID / "run")

    # A train run keeps the recipe's cadence, and Halo's output_dir is a directory of its own: the attempt that holds
    # this config (and RUN.json) is never inside it, or Halo's non-empty-output_dir guard would abort the run.
    train = configs["train"]
    assert train["eval_strategy"] == "steps"
    assert train["eval_steps"] == train["save_steps"] == 25
    assert train["save_total_limit"] == 4
    assert type(train["save_steps"]) is int and type(train["num_train_epochs"]) is float
    assert train["run_name"] == "lora-v1"
    assert train["output_dir"] == str(pathlib.Path(tmp_path) / "lora-v1")
    assert "_attempts" not in pathlib.Path(train["output_dir"]).parts
    assert "resume_from_checkpoint" not in train


def test_the_real_halo_parser_accepts_the_base_and_the_derived_configs(tmp_path):
    """Halo's own parser builds the four dataclasses from each YAML, so an unknown key or a bad value fails here.

    The dataclasses and their order are `scripts/training/sft.py`'s, and the two steps are
    `halo/entrypoints/script.py`'s `parse_script_args`: the toolkit's YAML reader, then the dataclasses. The process
    group, the filesystem check and the log tee around them are left out, as Halo's own CPU config tests do, and the
    run is parsed as a CPU run (`use_cpu`, `bf16` off) since this machine has no GPUs to parse it against.
    """
    pytest.importorskip("torch")
    trl = pytest.importorskip("trl")
    try:
        from halo.configs.parallelism_arguments import ParallelismArguments
        from halo.configs.parser import HaloArgumentParser
        from halo.configs.script_arguments import ModelArguments
        from halo.configs.sft import SFTScriptArguments
    except ImportError as error:                           # Halo's own dependencies are not installed
        pytest.skip(f"halo is not importable here: {error}")

    app, configs = derived_configs(tmp_path)
    configs["audited"] = app.train_config(
        CONFIG, "/data/sft_audited/hf_dataset", 98304, "audited-sft-01", tmp_path / "audited", audited=True
    )
    parser = HaloArgumentParser((SFTScriptArguments, trl.SFTConfig, ModelArguments, ParallelismArguments))
    for name, config in (("base", config_values()), *configs.items()):
        path = pathlib.Path(tmp_path) / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        values = parser.load_values([str(path)])
        args, sft_config, model_config, dist_args = parser.parse_dict({**values, "use_cpu": True, "bf16": False})

        assert sft_config.max_length == config["max_length"]
        assert sft_config.output_dir == config["output_dir"]
        assert model_config.model_revision == config["model_revision"]
        assert model_config.model_name_or_path == config["model_name_or_path"]
        assert dist_args.expert_parallel_size == config["expert_parallel_size"]
        assert str(args.dataset[0]) == config["dataset"][0]
