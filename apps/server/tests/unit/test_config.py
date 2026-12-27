"""Typed configuration from `PARLORA_` environment variables (design D9, D19)."""

from pathlib import Path

import pytest

from parlora_server.config import Settings, SettingsError, load_settings

pytestmark = pytest.mark.unit

SECRET_URL = "postgresql+asyncpg://parlora:s3cr3t-pa55@db.internal:5432/parlora"  # noqa: S105 - fake


def test_defaults_target_the_local_stack(clean_env: None) -> None:
    settings = Settings(_env_file=None)

    url = settings.database.url.get_secret_value()
    assert url.startswith("postgresql+asyncpg://")
    assert ":5433/" in url, "the local stack avoids the host's default PostgreSQL port"
    assert str(settings.llm.base_url) == "http://host.docker.internal:11434/"
    assert settings.cors_origins == ["http://localhost:3000"]


def test_nested_values_come_from_double_underscore_variables(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_DATABASE__URL", SECRET_URL)
    monkeypatch.setenv("PARLORA_LLM__BASE_URL", "http://127.0.0.1:11434")

    settings = Settings(_env_file=None)

    assert settings.database.url.get_secret_value() == SECRET_URL
    assert str(settings.llm.base_url) == "http://127.0.0.1:11434/"


def test_database_url_is_never_shown_in_reprs(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_DATABASE__URL", SECRET_URL)

    settings = Settings(_env_file=None)

    assert "s3cr3t-pa55" not in repr(settings)
    assert "s3cr3t-pa55" not in str(settings.model_dump())


def test_cors_origins_are_a_flat_json_list(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_CORS_ORIGINS", '["http://localhost:8000", "https://app.example"]')

    settings = Settings(_env_file=None)

    assert settings.cors_origins == ["http://localhost:8000", "https://app.example"]


@pytest.mark.parametrize(
    "origins",
    [
        '["*"]',
        '["http://localhost:3000", "*"]',
        '["http://localhost:3000/path"]',
        '["localhost:3000"]',
        '["ftp://localhost"]',
    ],
)
def test_invalid_cors_origins_fail_fast(
    monkeypatch: pytest.MonkeyPatch, clean_env: None, origins: str
) -> None:
    monkeypatch.setenv("PARLORA_CORS_ORIGINS", origins)

    with pytest.raises(SettingsError, match="PARLORA_CORS_ORIGINS"):
        load_settings(env_file=None)


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "mysql://parlora:s3cr3t-pa55@localhost/parlora",
        "postgresql://parlora:s3cr3t-pa55@localhost/parlora",
        "postgresql+asyncpg://parlora:s3cr3t-pa55@/parlora",
    ],
)
def test_invalid_database_url_names_the_variable_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, clean_env: None, url: str
) -> None:
    monkeypatch.setenv("PARLORA_DATABASE__URL", url)

    with pytest.raises(SettingsError) as excinfo:
        load_settings(env_file=None)

    message = str(excinfo.value)
    assert "PARLORA_DATABASE__URL" in message
    assert "s3cr3t-pa55" not in message
    assert url not in message


def test_load_settings_reads_a_dotenv_file(tmp_path: Path, clean_env: None) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('PARLORA_CORS_ORIGINS=["http://localhost:4000"]\n', encoding="utf-8")

    settings = load_settings(env_file=env_file)

    assert settings.cors_origins == ["http://localhost:4000"]


def test_tts_provider_defaults_to_cuda(clean_env: None) -> None:
    assert Settings(_env_file=None).tts.provider == "cuda"


def test_tts_provider_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_TTS__PROVIDER", "cpu")
    assert Settings(_env_file=None).tts.provider == "cpu"

    monkeypatch.setenv("PARLORA_TTS__PROVIDER", "tpu")
    with pytest.raises(SettingsError, match="PARLORA_TTS__PROVIDER"):
        load_settings(env_file=None)


def test_voice_models_default_to_the_measured_ones(clean_env: None) -> None:
    settings = Settings(_env_file=None)

    assert (settings.stt.model, settings.stt.compute_type, settings.stt.device) == (
        "large-v3-turbo",
        "int8",
        "cuda",
    )
    assert settings.stt.beam_size == 1, "greedy decoding (ADR 0010 amendment)"
    assert settings.llm.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.llm.num_ctx == 4096
    assert settings.llm.keep_alive == -1, "the model stays resident between turns"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PARLORA_STT__DEVICE", "tpu"),
        ("PARLORA_STT__COMPUTE_TYPE", "int3"),
        ("PARLORA_STT__BEAM_SIZE", "0"),
        ("PARLORA_LLM__MODEL", ""),
        ("PARLORA_LLM__NUM_CTX", "128"),
        ("PARLORA_LLM__BASE_URL", "ftp://localhost:11434"),
    ],
)
def test_invalid_voice_settings_fail_fast(
    monkeypatch: pytest.MonkeyPatch, clean_env: None, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(SettingsError, match=name):
        load_settings(env_file=None)


def test_voice_and_turn_detection_defaults(clean_env: None) -> None:
    settings = Settings(_env_file=None)

    assert settings.voice.enabled is True
    assert settings.tts.voice == "af_heart"
    assert settings.vad.stop_secs == 0.2, "short VAD silence: Smart Turn decides the turn"


def test_the_turn_fallback_comes_from_the_level_not_from_a_setting(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_VAD__TURN_FALLBACK_SECS", "5")

    settings = Settings(_env_file=None)

    assert not hasattr(settings.vad, "turn_fallback_secs")


def test_voice_can_be_disabled(monkeypatch: pytest.MonkeyPatch, clean_env: None) -> None:
    monkeypatch.setenv("PARLORA_VOICE__ENABLED", "false")

    assert Settings(_env_file=None).voice.enabled is False


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PARLORA_VAD__CONFIDENCE", "1.5"),
        ("PARLORA_VAD__STOP_SECS", "0"),
        ("PARLORA_TTS__VOICE", "../etc/passwd"),
    ],
)
def test_invalid_turn_detection_settings_fail_fast(
    monkeypatch: pytest.MonkeyPatch, clean_env: None, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(SettingsError, match=name):
        load_settings(env_file=None)


def test_ice_is_left_to_aiortc_by_default(clean_env: None) -> None:
    voice = Settings(_env_file=None).voice

    assert voice.ice_host is None, "the default stack publishes no UDP port (ADR 0003)"
    assert (voice.ice_port_min, voice.ice_port_max) == (40000, 40019)


def test_ice_host_and_range_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, clean_env: None
) -> None:
    monkeypatch.setenv("PARLORA_VOICE__ICE_HOST", "192.0.2.10")
    monkeypatch.setenv("PARLORA_VOICE__ICE_PORT_MIN", "41000")
    monkeypatch.setenv("PARLORA_VOICE__ICE_PORT_MAX", "41004")

    voice = Settings(_env_file=None).voice

    assert voice.ice_host == "192.0.2.10"
    assert voice.ice_ports == range(41000, 41005)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PARLORA_VOICE__ICE_HOST", "my-laptop.local"),
        ("PARLORA_VOICE__ICE_HOST", "::1"),
        ("PARLORA_VOICE__ICE_PORT_MIN", "80"),
        ("PARLORA_VOICE__ICE_PORT_MAX", "70000"),
    ],
)
def test_invalid_ice_settings_fail_fast(
    monkeypatch: pytest.MonkeyPatch, clean_env: None, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(SettingsError, match=name):
        load_settings(env_file=None)


def test_ice_range_must_not_be_reversed(monkeypatch: pytest.MonkeyPatch, clean_env: None) -> None:
    monkeypatch.setenv("PARLORA_VOICE__ICE_PORT_MIN", "40010")
    monkeypatch.setenv("PARLORA_VOICE__ICE_PORT_MAX", "40000")

    with pytest.raises(SettingsError, match="PARLORA_VOICE__ICE_PORT_MAX"):
        load_settings(env_file=None)
