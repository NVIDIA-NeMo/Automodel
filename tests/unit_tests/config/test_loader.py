# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import textwrap
from copy import deepcopy
from pathlib import Path
from typing import Any, get_type_hints

import pytest
import yaml

from nemo_automodel.components.config.loader import (
    ConfigNode,
    _resolve_target,
    load_module_from_file,
    load_yaml_config,
    resolve_yaml_env_vars,
    translate_value,
)


@pytest.fixture()
def tmp_module(tmp_path: Path, monkeypatch):
    """
    Creates a throw-away Python module on disk, adds its directory to sys.path,
    imports and yields it.  Each test using this fixture receives an independent
    module namespace.
    """

    def _factory(name: str, source: str) -> Any:
        mod_path = tmp_path / f"{name}.py"
        mod_path.write_text(textwrap.dedent(source))
        # Prepend tmp_path to sys.path so importlib can find the module
        monkeypatch.syspath_prepend(str(tmp_path))
        return importlib.import_module(name)

    return _factory


@pytest.fixture()
def typed_module(tmp_module):
    return tmp_module(
        "typed_nested_config",
        """
        from __future__ import annotations
        from dataclasses import dataclass, field
        from typing import Optional

        @dataclass(frozen=True)
        class Leaf:
            value: str = "default"

        @dataclass
        class Parent:
            child: Optional[Leaf] = field(default=None, metadata={"instantiate": True})
            children: tuple[Leaf, ...] = field(default=(), metadata={"instantiate": True})
            items: list[Leaf] | None = field(default=None, metadata={"instantiate": True})
            mapping: dict[str, str] | None = None
            dimensions: tuple[int, ...] = ()
            plain_child: Optional[Leaf] = None

        class Untyped:
            def __init__(self, child):
                self.child = child

        @dataclass
        class Branch:
            leaf: Leaf
            leaves: tuple[Leaf, ...]
            dimensions: tuple[int, ...]
            items: list[Leaf] | None = None

        @dataclass
        class Root:
            branch: Branch = field(metadata={"instantiate": True})
            plain_branch: Branch
        """,
    )


def test_dataclass_opt_in_converts_entire_plain_typed_subtree(typed_module: Any) -> None:
    """Construct three levels without marking descendants or changing a sibling."""
    branch = {"leaf": {"value": "first"}, "leaves": [{"value": "second"}], "dimensions": [32, 32]}
    raw = {"_target_": typed_module.Root, "branch": deepcopy(branch), "plain_branch": deepcopy(branch)}
    original = deepcopy(raw)
    node = ConfigNode(raw)

    obj = node.instantiate()
    assert isinstance(obj, typed_module.Root)
    assert isinstance(obj.branch, typed_module.Branch)
    assert isinstance(obj.branch.leaf, typed_module.Leaf)
    assert obj.branch.leaf.value == "first"
    assert isinstance(obj.branch.leaves, tuple)
    assert obj.branch.leaves == (typed_module.Leaf("second"),)
    assert obj.branch.dimensions == (32, 32)
    assert isinstance(obj.plain_branch, dict)
    assert isinstance(obj.plain_branch["leaf"], dict)
    assert isinstance(obj.plain_branch["leaves"], list)
    assert isinstance(obj.plain_branch["dimensions"], list)
    assert obj.plain_branch == branch
    assert node.instantiate() == obj
    assert node.instantiate(branch=branch).branch is branch
    assert raw == node.raw_config == node.to_dict() == original


def test_dataclass_plain_nested_yaml_is_typed_only_at_instantiate(typed_module):
    raw = {
        "_target_": typed_module.Parent,
        "child": {"value": "first"},
        "children": [{"value": "second"}],
        "items": [{"value": "third"}],
        "mapping": {"ordinary": "mapping"},
        "dimensions": [32, 32],
        "plain_child": {"value": "unchanged"},
    }
    node = ConfigNode(raw)
    obj = node.instantiate()
    assert obj.child == typed_module.Leaf("first")
    assert obj.children == (typed_module.Leaf("second"),)
    assert obj.items == [typed_module.Leaf("third")]
    assert obj.mapping == raw["mapping"]
    assert isinstance(obj.dimensions, list) and obj.dimensions == [32, 32]
    assert isinstance(obj.plain_child, dict) and obj.plain_child == raw["plain_child"]
    assert node.raw_config == node.to_dict() == raw
    assert node.instantiate() == obj
    assert ConfigNode({"_target_": typed_module.Parent, "child": None}).instantiate().child is None


def test_dataclass_runtime_override_retains_identity_and_literal_environment_text(typed_module):
    node = ConfigNode({"_target_": typed_module.Parent, "child": {"unknown": True}})
    child = typed_module.Leaf("${UNDEFINED_RUNTIME_VALUE}")
    assert node.instantiate(child=child).child is child
    mapping = {"value": "${UNDEFINED_RUNTIME_VALUE}"}
    assert node.instantiate(child=mapping).child is mapping


@pytest.mark.parametrize("field_name", ["child", "children", "items"])
@pytest.mark.parametrize("factory_result", [{"runtime_only": 1}, {"value": "explicit"}])
def test_typed_fields_preserve_explicit_factory_results(
    typed_module: Any, field_name: str, factory_result: dict[str, int | str]
) -> None:
    calls: list[bool] = []

    def factory() -> dict[str, int | str]:
        calls.append(True)
        return factory_result

    explicit = {"_target_": factory}
    value = explicit if field_name == "child" else [explicit, {"value": "plain"}]
    obj = ConfigNode({"_target_": typed_module.Parent, field_name: value}).instantiate()
    result = getattr(obj, field_name)
    if field_name != "child":
        assert isinstance(result, tuple if field_name == "children" else list)
        assert result[1] == typed_module.Leaf("plain")
        result = result[0]
    assert type(result) is dict and result == factory_result
    assert calls == [True]


def test_typed_sequence_preserves_explicit_container_factory(typed_module: Any) -> None:
    value = [{"runtime_only": 1}]
    node = ConfigNode({"_target_": typed_module.Parent, "children": {"_target_": lambda: value}})
    assert node.instantiate().children == value
    assert isinstance(node.instantiate().children, list)


@pytest.mark.parametrize("field_name", ["leaf", "leaves", "items", "dimensions"])
def test_plain_typed_subtree_preserves_whole_field_factories(typed_module: Any, field_name: str) -> None:
    """Explicit targets win inside the opted-in subtree, without changing its unmarked sibling."""
    factory_result = {"runtime_only": 1} if field_name == "leaf" else [{"runtime_only": 1}]
    if field_name == "dimensions":
        factory_result = [32, 64]
    calls: list[bool] = []

    def factory() -> dict[str, int] | list[dict[str, int]] | list[int]:
        calls.append(True)
        return factory_result

    branch = {"leaf": {"value": "plain"}, "leaves": [{"value": "plain"}], "dimensions": [32, 32]}
    branch[field_name] = {"_target_": factory}
    raw = {"_target_": typed_module.Root, "branch": deepcopy(branch), "plain_branch": deepcopy(branch)}
    original = deepcopy(raw)
    node = ConfigNode(raw)
    result = node.instantiate()
    actual = getattr(result.branch, field_name)
    assert type(actual) is type(factory_result) and actual == factory_result
    assert calls == [True]
    assert result.plain_branch == branch
    assert node.raw_config == node.to_dict() == raw == original
    assert node.instantiate(branch=branch).branch is branch
    assert calls == [True], "runtime overrides must bypass configured factories"


def test_dataclass_nested_unknown_fields_are_not_silently_dropped(typed_module):
    node = ConfigNode({"_target_": typed_module.Parent, "children": [{"unknown": True}]})
    with pytest.raises(TypeError, match="unknown"):
        node.instantiate()


def test_non_dataclass_targets_keep_plain_mapping_semantics(typed_module):
    child = {"value": "unchanged"}
    obj = ConfigNode({"_target_": typed_module.Untyped, "child": child}).instantiate()
    assert obj.child == child
    assert isinstance(obj.child, dict)


@pytest.mark.parametrize("metadata", [{}, {"instantiate": False}, {"instantiate": 1}])
@pytest.mark.parametrize("optional_type", ["int | None", "Missing | None", "RuntimeOnly[int] | None"])
def test_existing_dataclasses_keep_lists_and_dicts_without_evaluating_hints(tmp_module, monkeypatch, metadata, optional_type):
    monkeypatch.delitem(sys.modules, "existing_dataclass_config", raising=False)
    module = tmp_module(
        "existing_dataclass_config",
        f"""
        from __future__ import annotations
        from dataclasses import dataclass, field

        RuntimeOnly = int

        @dataclass
        class Child:
            size: int = 4

        @dataclass
        class ExistingSettings:
            dimensions: tuple[int, ...] = field(metadata={metadata!r})

        @dataclass
        class ExistingParent:
            child: Child = field(metadata={metadata!r})
            optional: {optional_type} = None
        """,
    )
    monkeypatch.setattr("nemo_automodel.components.config.loader.get_type_hints", lambda _: pytest.fail("unexpected hints"))
    settings = ConfigNode({"_target_": module.ExistingSettings, "dimensions": [32, 32]}).instantiate()
    parent = ConfigNode({"_target_": module.ExistingParent, "child": {"size": 4}}).instantiate()
    assert type(settings.dimensions) is list and settings.dimensions == [32, 32]
    assert type(parent.child) is dict and parent.child == {"size": 4}
    assert parent.optional is None


@pytest.mark.parametrize("override", [False, True])
def test_omitted_or_overridden_opt_in_field_does_not_evaluate_hints(typed_module, monkeypatch, override):
    monkeypatch.setattr("nemo_automodel.components.config.loader.get_type_hints", lambda _: pytest.fail("unexpected hints"))
    child = {"value": "${UNDEFINED_RUNTIME_VALUE}"}
    node = ConfigNode({"_target_": typed_module.Parent, **({"child": {"unknown": True}} if override else {})})
    obj = node.instantiate(**({"child": child} if override else {}))
    assert obj.child is (child if override else None)


@pytest.fixture(params=["Missing | None", "RuntimeOnly[int] | None"], ids=["name_error", "type_error"])
def unresolved_hints_module(tmp_module, request):
    name = f"unresolved_config_{request.node.callspec.id.replace('-', '_')}"
    module = tmp_module(
        name,
        f"""
        from __future__ import annotations
        from dataclasses import dataclass, field
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from collections import Counter as Missing

        RuntimeOnly = int

        @dataclass
        class Known:
            value: int = 0

        @dataclass
        class Config:
            scalar: int = 0
            optional: {request.param} = None
            child: Known | None = field(default=None, metadata={{"instantiate": True}})

        @dataclass
        class Parent:
            config: Config | None = field(default=None, metadata={{"instantiate": True}})
        """,
    )
    assert "Missing" not in vars(module)
    with pytest.raises(NameError if request.param.startswith("Missing") else TypeError):
        get_type_hints(module.Config)
    try:
        yield module
    finally:
        sys.modules.pop(name, None)


def test_dataclass_unresolved_omitted_annotation_keeps_scalar_instantiation(unresolved_hints_module):
    module = unresolved_hints_module
    obj = ConfigNode({"_target_": f"{module.__name__}.Config", "scalar": "7"}).instantiate()
    assert isinstance(obj, module.Config)
    assert obj.scalar == 7
    assert obj.optional is None
    assert obj.child is None


@pytest.mark.parametrize("placement", ["top", "nested_plain", "nested_target"])
@pytest.mark.parametrize("explicit_child", [False, True])
def test_dataclass_unresolved_hints_preserve_mapping_and_target_semantics(
    unresolved_hints_module, placement, explicit_child
):
    module = unresolved_hints_module
    child = {"value": 9}
    if explicit_child:
        child["_target_"] = f"{module.__name__}.Known"
    raw = {"scalar": 7, "child": child}
    if placement != "nested_plain":
        raw["_target_"] = f"{module.__name__}.Config"
    if placement != "top":
        raw = {"_target_": f"{module.__name__}.Parent", "config": raw}
    node = ConfigNode(raw)
    obj = node.instantiate()
    if placement != "top":
        obj = obj.config
    assert isinstance(obj, module.Config)
    assert obj.scalar == 7
    assert obj.optional is None
    # A plain nested mapping never gets typed when the class hints fail.
    # Explicit nested targets retain the pre-existing instantiation behavior.
    if explicit_child and placement != "nested_plain":
        assert obj.child == module.Known(9)
    else:
        assert isinstance(obj.child, dict)
        # Targets inside plain mappings are resolved but not instantiated.
        expected = {"value": 9, "_target_": module.Known} if explicit_child else child
        assert obj.child == expected
    assert node.raw_config == raw


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("none", None),
        ("None", None),
        ("true", True),
        ("True", True),
        ("false", False),
        ("False", False),
        ("123", 123),  # int via literal_eval
        ("3.14", 3.14),  # float via literal_eval
        ("{'a': 1}", {"a": 1}),  # dict via literal_eval
        ("[1, 2, 3]", [1, 2, 3]),
        ("not_a_number", "not_a_number"),  # fall-back → original string
    ],
)
def test_translate_value(raw, expected):
    """translate_value must return the proper Python object for all branches."""
    assert translate_value(raw) == expected


def test_resolve_target_regular_import(tmp_module):
    """_resolve_target resolves objects that live in a regular importable module."""
    mod = tmp_module(
        "my_module",
        """
        class Dummy:
            pass

        def add(a, b):
            return a + b
        """,
    )
    assert _resolve_target("my_module.Dummy") is mod.Dummy
    assert _resolve_target("my_module.add") is mod.add


def test_resolve_target_filesystem_fallback(tmp_path, monkeypatch):
    """
    If the dotted path cannot be imported directly as a package/module,
    _resolve_target should scan sys.path for a .py file and load it dynamically.
    """
    src = tmp_path / "lonely.py"
    src.write_text("answer = 42\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    # Remove “lonely” from sys.modules to guarantee the fallback code-path
    sys.modules.pop("lonely", None)

    assert _resolve_target("lonely.answer") == 42


def test_resolve_target_error():
    """An unknown dotted path should raise ImportError."""
    with pytest.raises(ImportError):
        _resolve_target("surely.does.not.exist")


def test_resolve_target_reports_missing_dependency_of_existing_module(tmp_path: Path, monkeypatch):
    """A dependency missing inside an existing module surfaces as itself, not as a missing attribute."""
    (tmp_path / "needs_missing_dep.py").write_text(
        "import nemo_automodel_missing_dependency_for_test  # noqa: F401\n\nclass Target:\n    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ModuleNotFoundError, match="nemo_automodel_missing_dependency_for_test"):
        _resolve_target("needs_missing_dep.Target")


def test_confignode_wrap_and_fn_resolution(tmp_module):
    """
    * Scalar values must be translated.
    * Keys ending with _fn must be resolved to callables.
    * Nested dicts and lists must become ConfigNodes or wrapped children.
    """
    mod = tmp_module(
        "wrap_mod",
        """
        def echo(x): return x
        """,
    )
    cfg_dict = {
        "int_val": "123",
        "my_fn": "wrap_mod.echo",  # note the *_fn suffix
        "nested": {"flag": "True"},
        "listy": ["1", "2", "3"],
    }
    cfg = ConfigNode(cfg_dict)

    assert cfg.int_val == 123
    assert callable(cfg.my_fn) and cfg.my_fn is mod.echo
    assert isinstance(cfg.nested, ConfigNode) and cfg.nested.flag is True
    assert cfg.listy == [1, 2, 3]


def test_dotted_get_set_contains():
    cfg = ConfigNode({})
    cfg.set_by_dotted("foo.bar.baz", "456")
    assert cfg.get("foo.bar.baz") == 456
    assert "foo.bar.baz" in cfg
    # List indexing inside dotted path
    cfg.set_by_dotted("arr.values", ["a", "b", "c"])
    assert cfg.get("arr.values.1") == "b"
    assert cfg.get("non.existent", default="sentinel") == "sentinel"


def test_contains_matches_get_for_leaves_and_lists():
    cfg = ConfigNode({"optimizer": {"lr": 0.1, "betas": [0.9, 0.95]}, "peft": None, "steps": 0})
    for key in ("optimizer.lr", "optimizer.betas", "optimizer.betas.1", "optimizer.betas.-1", "peft", "steps"):
        assert key in cfg
    for key in ("optimizer.lr.foo", "optimizer.betas.7", "optimizer.betas.x", "peft.dim", "steps.max", "nope"):
        assert key not in cfg
        assert cfg.get(key, "sentinel") == "sentinel"


def test_set_by_dotted_indexes_into_lists():
    cfg = ConfigNode({"optimizer": {"betas": [0.9, 0.95]}, "ds": [{"path": "a"}, {"path": "b"}]})

    cfg.set_by_dotted("optimizer.betas.1", "0.98")
    cfg.set_by_dotted("ds.1.path", "z")
    cfg.set_by_dotted("ds.0", {"path": "y", "split": "train"})

    assert cfg.optimizer.betas == [0.9, 0.98]
    assert isinstance(cfg.ds, list) and len(cfg.ds) == 2
    assert cfg.get("ds.1.path") == "z"
    assert isinstance(cfg.ds[0], ConfigNode) and cfg.ds[0].to_dict() == {"path": "y", "split": "train"}
    with pytest.raises(IndexError):
        cfg.set_by_dotted("ds.2.path", "w")
    with pytest.raises(IndexError):
        cfg.set_by_dotted("optimizer.betas.x", 0.5)
    assert cfg.optimizer.betas == [0.9, 0.98]


def test_cli_override_of_list_element_keeps_the_list(tmp_path: Path):
    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("optimizer:\n  lr: 1.0e-5\n  betas: [0.9, 0.95]\n")

    cfg = parse_args_and_load_config(argv=["--config", str(cfg_path), "--optimizer.betas.1", "0.98"])

    assert cfg.optimizer.betas == [0.9, 0.98]


def test_instantiate_simple(tmp_module):
    """
    Instantiate a simple object with scalar arguments supplied as strings
    that must be translated to int.
    """
    mod = tmp_module(
        "factory_mod",
        """
        class Point:
            def __init__(self, x=0, y=0):
                self.x = x
                self.y = y
        """,
    )
    cfg = ConfigNode(
        {"_target_": "factory_mod.Point", "x": "1", "y": "2"},
    )
    obj = cfg.instantiate()
    assert isinstance(obj, mod.Point)
    assert (obj.x, obj.y) == (1, 2)


@pytest.mark.parametrize(
    "path, exists",
    [
        ("factory_mod", True),
        ("NO_FACTORY_MOD", False),
    ],
)
def test_instantiate_path_simple(tmp_module, path, exists):
    """
    Instantiate a simple object with scalar arguments supplied as strings
    that must be translated to int.
    """
    mod = tmp_module(
        "factory_mod",
        """
        class Point:
            def __init__(self, x=0, y=0):
                self.x = x
                self.y = y
        """,
    )
    cfg = ConfigNode(
        {"factory_mod": {"_target_": "factory_mod.Point", "x": "1", "y": "2"}},
    )
    obj = cfg.instantiate_path(path)
    if exists:
        assert isinstance(obj, mod.Point)
        assert (obj.x, obj.y) == (1, 2)
    else:
        assert obj is None


def test_instantiate_simple_raises(tmp_module):
    """
    Instantiate a simple object with scalar arguments supplied as strings
    that must be translated to int.
    """
    mod = tmp_module(  # noqa: F841
        "factory_mod",
        """
        class Point:
            def __init__(self, x=0, y=0):
                self.x = x
                self.y = y
        """,
    )
    cfg = ConfigNode(
        {"_target_": "factory_mod.Point", "x1": "1", "y": "2"},
    )
    with pytest.raises(TypeError, match=r"Point.__init__.. got an unexpected keyword argument 'x1'"):
        obj = cfg.instantiate()  # noqa: F841


def test_instantiate_nested(tmp_module):
    """Nested ConfigNodes with their own _target_ must be instantiated first."""
    mod = tmp_module(  # noqa: F841
        "nested_mod",
        """
        def to_int(value):
            return int(value)

        class Box:
            def __init__(self, width, height):
                self.width = width
                self.height = height
        """,
    )
    cfg = ConfigNode(
        {
            "_target_": "nested_mod.Box",
            "width": "3",
            "height": {
                "_target_": "nested_mod.to_int",
                "value": "7",
            },
        }
    )
    box = cfg.instantiate()
    assert (box.width, box.height) == (3, 7)  # height collected from nested call


def test_instantiate_with_overrides(tmp_module):
    """Keyword overrides passed to instantiate() must take precedence."""
    mod = tmp_module(  # noqa: F841
        "override_mod",
        """
        class Pair:
            def __init__(self, a, b):
                self.a = a
                self.b = b
        """,
    )
    cfg = ConfigNode({"_target_": "override_mod.Pair", "a": "10", "b": "20"})
    pair = cfg.instantiate(b=99)
    assert (pair.a, pair.b) == (10, 99)


def test_instantiate_missing_target():
    """Calling instantiate() without a _target_ key should raise AttributeError."""
    with pytest.raises(AttributeError):
        ConfigNode({"foo": "bar"}).instantiate()


def test_to_dict_roundtrip():
    src = {"alpha": "1", "beta": {"gamma": "True"}}
    cfg = ConfigNode(src)
    roundtrip = cfg.to_dict()
    # translate_value means "1"->1 and "True"->True
    assert roundtrip == {"alpha": 1, "beta": {"gamma": True}}


def test_repr_contains_paths():
    """
    __repr__/__str__ aren’t tested for exact formatting, only that they include
    top-level keys and are well-formed strings (no exceptions).
    """
    cfg = ConfigNode({"x": "1", "y": "2"})
    s = str(cfg)
    assert "x:" in s and "y:" in s


def test_get_as_string_returns_existing_values_and_handles_missing_keys():
    cfg = ConfigNode({"_target_": "builtins.len", "my_fn": "builtins.len", "name": "qwen", "lr": 1e-4, "flag": True})

    assert cfg.get_as_string("_target_") == "builtins.len"
    assert cfg.get_as_string("my_fn") == "builtins.len"
    assert cfg.get_as_string("name") == "qwen"
    assert cfg.get_as_string("lr") == str(1e-4)
    assert cfg.get_as_string("flag") == "True"
    assert cfg.get_as_string("missing", default="fallback") == "fallback"
    assert cfg.get_as_string("_original_strings", default="hidden") == "hidden"

    with pytest.raises(KeyError, match="missing"):
        cfg.get_as_string("missing")
    with pytest.raises(KeyError, match="_raw_config"):
        cfg.get_as_string("_raw_config")


def test_str_does_not_include_internal_original_strings_mapping():
    """
    ConfigNode keeps a private `_original_strings` mapping for `_target_` and `*_fn` keys.
    This internal bookkeeping must never show up in `str(cfg)` / `repr(cfg)`.
    """
    cfg = ConfigNode({"_target_": "builtins.len", "my_fn": "builtins.len", "x": "1"})
    # Ensure the mapping is actually populated so the test is meaningful.
    assert cfg.get_as_string("_target_") == "builtins.len"
    assert cfg.get_as_string("my_fn") == "builtins.len"

    assert "_original_strings" not in str(cfg)
    assert "_original_strings" not in repr(cfg)


def test_to_yaml_dict_serializes_noncallable_target_overrides():
    """Intentional target and callback replacements must not revert to their original imports."""
    cfg = ConfigNode({"_target_": "builtins.len", "callback_fn": "builtins.len"})
    cfg._target_ = "builtins.sorted"
    cfg.callback_fn = None

    assert cfg.to_yaml_dict(use_orig_values=True) == {
        "_target_": "builtins.sorted",
        "callback_fn": None,
    }


def test_to_yaml_dict_uses_live_callable_when_original_target_cannot_resolve():
    """A stale original import must not mask a serializable live callable."""
    cfg = ConfigNode({"_target_": "builtins.len"})
    cfg._target_ = sorted
    cfg._original_strings["_target_"] = "missing.module.target"

    assert cfg.to_yaml_dict(use_orig_values=True)["_target_"] == "builtins.sorted"


def test_to_yaml_dict_emits_tuples_as_safe_loadable_lists():
    """CLI tuple literals must serialize as plain YAML sequences, not `!!python/tuple`."""
    cfg = ConfigNode({"optimizer": {"lr": 1e-4}})
    cfg.set_by_dotted("optimizer.betas", translate_value("(0.9, 0.95)"))
    cfg.set_by_dotted("shapes", translate_value("[(1, 2), (3, 4)]"))

    out = cfg.to_yaml_dict(use_orig_values=True)

    assert out["optimizer"]["betas"] == [0.9, 0.95]
    assert out["shapes"] == [[1, 2], [3, 4]]
    assert yaml.safe_load(yaml.dump(out)) == out
    # The live config keeps the tuple for the components that consume it.
    assert cfg.optimizer.betas == (0.9, 0.95)


def test_load_yaml_config(tmp_path):
    """YAML helper must produce a ConfigNode with translated values."""
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        """
        learning_rate: "0.001"
        scheduler:
          step_size: "10"
          gamma: "0.5"
        """
    )
    cfg = load_yaml_config(str(yml))
    assert isinstance(cfg, ConfigNode)
    assert cfg.learning_rate == 0.001
    assert cfg.scheduler.step_size == 10
    assert cfg.scheduler.gamma == 0.5


def test_load_yaml_config_resolves_oc_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.databricks.local")
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        """
        dataset:
          delta_storage_options:
            DATABRICKS_HOST: ${oc.env:DATABRICKS_HOST}
        """
    )
    cfg = load_yaml_config(str(yml))
    assert cfg.dataset.delta_storage_options.DATABRICKS_HOST == "https://example.databricks.local"


def test_load_yaml_config_oc_env_default(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("NOT_SET", raising=False)
    yml = tmp_path / "cfg.yaml"
    yml.write_text("x: ${oc.env:NOT_SET,default_value}\n")
    cfg = load_yaml_config(str(yml))
    assert cfg.x == "default_value"


def test_load_yaml_config_oc_env_missing_raises(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("MISSING_ENV_VAR", raising=False)
    yml = tmp_path / "cfg.yaml"
    yml.write_text("x: ${oc.env:MISSING_ENV_VAR}\n")
    with pytest.raises(KeyError, match="MISSING_ENV_VAR"):
        _ = load_yaml_config(str(yml))


def test_load_yaml_config_resolves_braced_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("FOO_ENV", "bar")
    yml = tmp_path / "cfg.yaml"
    yml.write_text("x: ${FOO_ENV}\n")
    cfg = load_yaml_config(str(yml))
    assert cfg.x == "bar"
    s = str(cfg)
    assert "${FOO_ENV}" in s
    assert "bar" not in s


def test_load_yaml_config_resolves_dollar_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("FOO_ENV", "bar")
    yml = tmp_path / "cfg.yaml"
    yml.write_text("x: $FOO_ENV\n")
    cfg = load_yaml_config(str(yml))
    assert cfg.x == "bar"
    s = str(cfg)
    assert "$FOO_ENV" in s
    assert "bar" not in s


def test_load_yaml_config_resolves_dotted_env_var_name(monkeypatch, tmp_path: Path):
    # Dots are treated as part of the env var name.
    monkeypatch.setenv("foo.bar.baz", "qux")
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        """
        a: ${foo.bar.baz}
        b: $foo.bar.baz
        path: ${foo.bar.baz}/$foo.bar.baz
        """
    )
    cfg = load_yaml_config(str(yml))
    assert cfg.a == "qux"
    assert cfg.b == "qux"
    assert cfg.path == "qux/qux"
    # Printing should show original placeholders (avoid leaking resolved values).
    s = str(cfg)
    assert "${foo.bar.baz}" in s
    assert "$foo.bar.baz" in s
    assert "qux/qux" not in s


def test_resolved_env_var_value_is_not_expanded_again(monkeypatch, tmp_path: Path):
    # A resolved value is data: a `$` inside it must not be read as another reference.
    monkeypatch.setenv("DB_PASSWORD", "pa$word")
    monkeypatch.setenv("word", "should-not-be-used")
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        """
        braced: ${DB_PASSWORD}
        bare: $DB_PASSWORD
        embedded: user:${DB_PASSWORD}@host
        """
    )
    cfg = load_yaml_config(str(yml))
    assert cfg.braced == "pa$word"
    assert cfg.bare == "pa$word"
    assert cfg.embedded == "user:pa$word@host"


def test_env_var_default_may_reference_another_env_var(monkeypatch):
    monkeypatch.delenv("PRIMARY_DIR", raising=False)
    monkeypatch.setenv("FALLBACK_DIR", "/data")
    assert resolve_yaml_env_vars("${PRIMARY_DIR,$FALLBACK_DIR}/x") == "/data/x"
    monkeypatch.setenv("PRIMARY_DIR", "/fast")
    assert resolve_yaml_env_vars("${PRIMARY_DIR,$FALLBACK_DIR}/x") == "/fast/x"


def test_confignode_repr_uses_orig_value_for_oc_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("SECRET_ENV", "super_secret_value")
    yml = tmp_path / "cfg.yaml"
    yml.write_text("x: ${oc.env:SECRET_ENV}\n")
    cfg = load_yaml_config(str(yml))

    # Runtime value is resolved
    assert cfg.x == "super_secret_value"
    # But printing the config should not leak the resolved secret
    s = str(cfg)
    assert "${oc.env:SECRET_ENV}" in s
    assert "super_secret_value" not in s

    copied_value = deepcopy(cfg.x)
    assert copied_value == "super_secret_value"
    assert copied_value._orig_value == "${oc.env:SECRET_ENV}"


def test_load_module_from_file(tmp_path, monkeypatch):
    """With user modules enabled, the file is imported, its globals are accessible, and it gets a unique name."""
    monkeypatch.setattr("nemo_automodel.components.config.loader.ENABLE_USER_MODULES", True)
    py_file = tmp_path / "plugin.py"
    py_file.write_text(
        textwrap.dedent(
            """
            FOO = 123
            def bar():
                return "bar"
            """
        )
    )

    mod = load_module_from_file(py_file.as_posix())

    assert mod.__name__.endswith("plugin")  # dynamic name was created
    assert mod.FOO == 123
    assert mod.bar() == "bar"


def test_load_module_from_file_names_the_module_alike_in_every_process(tmp_path):
    """Every rank, and a later run, loads a file target under the same name, whatever its str hash salt."""
    py_file = tmp_path / "plugin.py"
    py_file.write_text("FOO = 123\n")
    script = (
        "import sys\n"
        "from nemo_automodel.components.config.loader import load_module_from_file\n"
        "print(load_module_from_file(sys.argv[1]).__name__)\n"
    )
    env = dict(os.environ, NEMO_ENABLE_USER_MODULES="1")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3]) + os.pathsep + env.get("PYTHONPATH", "")
    names = set()
    for seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", script, str(py_file)],
            env=dict(env, PYTHONHASHSEED=seed),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        names.add(result.stdout.strip())
    assert len(names) == 1
    assert names.pop().endswith("_plugin")


def test_resolve_target_non_string_passthrough():
    """If the input is already an object, it is returned unchanged."""
    assert _resolve_target(len) is len
    assert _resolve_target(42) == 42


def test_resolve_target_file_colon(tmp_path, monkeypatch):
    """With user modules enabled, `path/to/file.py:object_name` is resolved correctly."""
    monkeypatch.setattr("nemo_automodel.components.config.loader.ENABLE_USER_MODULES", True)
    script = tmp_path / "tools.py"
    script.write_text(
        textwrap.dedent(
            """
            def meaning():
                return 42
            """
        )
    )
    target = _resolve_target(f"{script}:{'meaning'}")

    # We get back the function object itself
    assert callable(target)
    assert target() == 42


def test_instantiate_skips_kwargs_overridden_nested(tmp_module):
    """Nested _target_ configs must NOT be instantiated when overridden by kwargs."""
    mod = tmp_module(
        "skip_mod",
        """
        call_count = 0

        def expensive_factory(value=0):
            import skip_mod
            skip_mod.call_count += 1
            return value

        class Container:
            def __init__(self, child, label="default"):
                self.child = child
                self.label = label
        """,
    )
    cfg = ConfigNode(
        {
            "_target_": "skip_mod.Container",
            "child": {"_target_": "skip_mod.expensive_factory", "value": "42"},
            "label": "from_config",
        }
    )

    pre_instantiated_child = "already_built"
    result = cfg.instantiate(child=pre_instantiated_child)

    assert result.child == "already_built"
    assert result.label == "from_config"
    assert mod.call_count == 0, "nested _target_ should not have been called when overridden by kwarg"


def test_resolve_target_asserts_on_non_py_suffix(tmp_path):
    """When the left part before ':' does not end in .py an AssertionError is raised."""
    bad = tmp_path / "data.txt"
    bad.write_text("x = 1")
    with pytest.raises(AssertionError):
        _resolve_target(f"{bad}:x")


def test_resolve_target_asserts_on_missing_file(tmp_path):
    """Missing script should raise AssertionError."""
    missing = tmp_path / "ghost.py"  # file is NOT created
    with pytest.raises(AssertionError):
        _resolve_target(f"{missing}:nothing")
