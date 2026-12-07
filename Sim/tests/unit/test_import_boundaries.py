"""Static import-boundary checks for the simulation package (Step 0).

Rules:
- core: no internal imports except core.
- contracts: core, contracts.
- config: core, contracts, config.
- perception: core, contracts, config, perception.
- mission: core, contracts, config, perception, mission.
- safety: core, contracts, config, perception, safety.
- training: core, contracts, config, training.
- envs: core, contracts, config, perception, mission, safety, training, envs, legacy.
- eval: core, contracts, config, envs, eval, legacy.
- logging: core, contracts, logging.
- cli: everything.
- legacy root modules: legacy, core, contracts.
- core/contracts must not import isaaclab, omni, carb, pxr or torch.
- no module may import the root-level `common` package (Sim-only scope).

Run directly:
    cd Sim && python tests/unit/test_import_boundaries.py
"""

from __future__ import annotations

import ast
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
PKG = SIM_ROOT / "airplan_sim"

LEGACY = {
    "velocity_env",
    "depth_sectors",
    "forward_range",
    "propulsion",
    "rendered_depth",
    "sector_avoidance",
    "airframe",
}

LAYERS: dict[str, set[str]] = {
    "core": {"core"},
    "contracts": {"core", "contracts"},
    "config": {"core", "contracts", "config"},
    "perception": {"core", "contracts", "config", "perception"},
    "mission": {"core", "contracts", "config", "perception", "mission"},
    "safety": {"core", "contracts", "config", "perception", "safety"},
    "training": {"core", "contracts", "config", "training"},
    "envs": {
        "core",
        "contracts",
        "config",
        "perception",
        "mission",
        "safety",
        "training",
        "envs",
        "legacy",
    },
    "eval": {"core", "contracts", "config", "envs", "eval", "legacy"},
    "logging": {"core", "contracts", "logging"},
    "cli": {
        "core",
        "contracts",
        "config",
        "perception",
        "mission",
        "safety",
        "training",
        "envs",
        "eval",
        "logging",
        "cli",
        "legacy",
    },
}

PURE = {"core", "contracts"}
FORBIDDEN_PURE_EXTERNAL = {"isaaclab", "omni", "carb", "pxr", "torch"}


def _package_of(path: Path) -> str | None:
    parts = path.relative_to(PKG).with_suffix("").parts
    if len(parts) >= 2:
        return parts[0]
    return None


def _target_package(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "airplan_sim" or len(parts) < 2:
        return None
    head = parts[1]
    if head in LEGACY:
        return "legacy"
    if head in LAYERS:
        return head
    return None


def _resolve_relative(node: ast.ImportFrom, path: Path) -> str | None:
    parts = list(path.relative_to(PKG).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        package_parts = parts[:-1]
    else:
        package_parts = parts[:-1]
    if node.level > 1:
        drop = node.level - 1
        package_parts = package_parts[: max(0, len(package_parts) - drop)]
    if node.module:
        package_parts += node.module.split(".")
    if not package_parts:
        return "airplan_sim"
    return ".".join(["airplan_sim", *package_parts])


def _iter_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    yield node.lineno, node.module
                if node.module == "airplan_sim":
                    for alias in node.names:
                        yield node.lineno, f"airplan_sim.{alias.name}"
            else:
                module = _resolve_relative(node, path)
                if module:
                    yield node.lineno, module


def _check_file(path: Path) -> None:
    package = _package_of(path)
    allowed = (LEGACY | {"core", "contracts", "legacy"}) if package is None else LAYERS[package]
    for lineno, module in _iter_imports(path):
        if module == "common" or module.startswith("common."):
            raise AssertionError(
                f"{path.relative_to(SIM_ROOT)}:{lineno}: root 'common' is out of scope"
            )
        target = _target_package(module)
        if target is None:
            if package in PURE:
                top = module.split(".")[0]
                if top in FORBIDDEN_PURE_EXTERNAL:
                    raise AssertionError(
                        f"{path.relative_to(SIM_ROOT)}:{lineno}: "
                        f"{package} must stay pure, found {module}"
                    )
            continue
        if target == "legacy":
            if "legacy" not in allowed:
                raise AssertionError(
                    f"{path.relative_to(SIM_ROOT)}:{lineno}: "
                    f"{package} may not import legacy module {module}"
                )
            continue
        if target not in allowed:
            raise AssertionError(
                f"{path.relative_to(SIM_ROOT)}:{lineno}: "
                f"{package} may not import {target} ({module}); allowed={sorted(allowed)}"
            )


def test_import_boundaries() -> None:
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        _check_file(path)


if __name__ == "__main__":
    test_import_boundaries()
    print("import boundary tests: OK")
