from pathlib import Path

from wingman.config import WingmanConfig


def test_config_uses_wingman_home_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WINGMAN_HOME", str(tmp_path))
    cfg = WingmanConfig.load()
    assert cfg.paths.home == tmp_path.resolve()
    assert cfg.paths.socket_path == (tmp_path / "run" / "wingman.sock").resolve()
    cfg.paths.ensure_directories()
    assert (tmp_path / "memory" / "projects").is_dir()
    assert (tmp_path / "blackbox").is_dir()


def test_config_loads_toml_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[session]\nidle_unload_seconds = 120\n'
        '[inference]\nmax_context_tokens = 16384\ninjection_strategy = "strategy_b"\n'
    )
    cfg = WingmanConfig.load(config_path=cfg_file, home=tmp_path)
    assert cfg.session.idle_unload_seconds == 120
    assert cfg.inference.max_context_tokens == 16384
    assert cfg.inference.injection_strategy == "strategy_b"
