"""Tests for the v278+ /api/performance format (devices plus series)."""

from __future__ import annotations

from typing import Any

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.llama_swap.const import DEFAULT_SCAN_INTERVAL, DOMAIN
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr

from .conftest import BASE_URL, async_advance, setup_integration

MIB = 1024 * 1024
NOW = 1796155698438
GPU = "pci:0000:01:00.0"


def _line(device: str, metric: str, unit: str, values: list[float]) -> dict[str, Any]:
    return {
        "device": device,
        "metric": metric,
        "unit": unit,
        "source": "test",
        "t": [NOW - 5000 * (len(values) - 1 - i) for i in range(len(values))],
        "v": values,
    }


@pytest.fixture
def series_payload() -> dict[str, Any]:
    """Return a v278-style /api/performance response."""
    return {
        "enabled": True,
        "now": NOW,
        "devices": [
            {"id": "system", "kind": "system", "index": 0, "name": "system"},
            {"id": "cpu:0", "kind": "cpu", "index": 0, "name": "core 0"},
            {"id": "cpu:1", "kind": "cpu", "index": 1, "name": "core 1"},
            {"id": "net:eth0", "kind": "net", "index": 2, "name": "eth0"},
            {"id": GPU, "kind": "gpu", "index": 0, "name": "NVIDIA GeForce RTX 4090"},
        ],
        "series": [
            _line("system", "load.1m", "", [0.5, 1.5]),
            _line("system", "load.5m", "", [0.4, 1.4]),
            _line("system", "load.15m", "", [0.3, 1.3]),
            _line("system", "mem.total", "bytes", [32000 * MIB, 32000 * MIB]),
            _line("system", "mem.used", "bytes", [8000 * MIB, 16000 * MIB]),
            _line("system", "swap.used", "bytes", [0, 128 * MIB]),
            _line("cpu:0", "cpu.util", "percent", [10.0, 30.0]),
            _line("cpu:1", "cpu.util", "percent", [20.0, 50.0]),
            _line("net:eth0", "net.recv", "bytes", [1, 2]),
            _line(GPU, "gpu.util", "percent", [5.0, 92.0]),
            _line(GPU, "gpu.temp", "celsius", [40, 66]),
            _line(GPU, "gpu.power", "watts", [40.0, 310.5]),
            _line(GPU, "gpu.fan", "percent", [30.0, 62.0]),
            _line(GPU, "gpu.mem.used", "bytes", [2000 * MIB, 19200 * MIB]),
            _line(GPU, "gpu.mem.total", "bytes", [24000 * MIB, 24000 * MIB]),
        ],
        "waitingForModel": [],
    }


def _mock_server(
    mock: AiohttpClientMocker,
    models_payload: dict[str, Any],
    running_payload: dict[str, Any],
    performance: dict[str, Any],
) -> None:
    mock.get(f"{BASE_URL}/v1/models", json=models_payload)
    mock.get(f"{BASE_URL}/running", json=running_payload)
    mock.get(f"{BASE_URL}/api/version", json={"version": "v278"})
    mock.get(f"{BASE_URL}/api/performance", json=performance)
    mock.get(f"{BASE_URL}/api/profiles", json={"active": None, "profiles": []})


async def test_series_format_sensors(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry,
    models_payload: dict[str, Any],
    running_payload: dict[str, Any],
    series_payload: dict[str, Any],
) -> None:
    """The newest value of each series feeds the same sensors as before."""
    _mock_server(aioclient_mock, models_payload, running_payload, series_payload)
    await setup_integration(hass, config_entry)

    assert hass.states.get("sensor.llama_local_8080_cpu_utilization").state == "40.0"
    assert hass.states.get("sensor.llama_local_8080_memory_utilization").state == "50.0"
    assert hass.states.get("sensor.llama_local_8080_load_average_1m").state == "1.5"

    assert hass.states.get("sensor.nvidia_geforce_rtx_4090_temperature").state == "66.0"
    assert hass.states.get("sensor.nvidia_geforce_rtx_4090_utilization").state == "92.0"
    assert hass.states.get("sensor.nvidia_geforce_rtx_4090_power_draw").state == "310.5"
    vram = hass.states.get("sensor.nvidia_geforce_rtx_4090_vram_utilization")
    assert float(vram.state) == pytest.approx(80.0)

    device_registry = dr.async_get(hass)
    assert device_registry.async_get_device_by_identifier(
        (DOMAIN, f"{config_entry.entry_id}_gpu_0"), config_entry.entry_id
    )


async def test_series_polls_with_after(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry,
    models_payload: dict[str, Any],
    running_payload: dict[str, Any],
    series_payload: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Later polls ask only for samples after the server's last "now"."""
    _mock_server(aioclient_mock, models_payload, running_payload, series_payload)
    await setup_integration(hass, config_entry)
    await async_advance(hass, freezer, DEFAULT_SCAN_INTERVAL + 1)

    perf_urls = [
        str(call[1])
        for call in aioclient_mock.mock_calls
        if "/api/performance" in str(call[1])
    ]
    assert "after=" not in perf_urls[0]
    lookback = max(60, DEFAULT_SCAN_INTERVAL * 3) * 1000
    assert perf_urls[-1].endswith(f"after={NOW - lookback}")


async def test_series_gpu_idle_pause(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry,
    models_payload: dict[str, Any],
    running_payload: dict[str, Any],
    series_payload: dict[str, Any],
) -> None:
    """A GPU listed without recent readings (idle pause) creates no entities."""
    series_payload["series"] = [
        line for line in series_payload["series"] if line["device"] != GPU
    ]
    _mock_server(aioclient_mock, models_payload, running_payload, series_payload)
    await setup_integration(hass, config_entry)

    assert hass.states.get("sensor.nvidia_geforce_rtx_4090_temperature") is None
    assert hass.states.get("sensor.llama_local_8080_cpu_utilization").state == "40.0"
