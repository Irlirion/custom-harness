from unittest.mock import patch

import pytest

from benchmarks.client import DEFAULT_CONFIG, Client, benchmark_config


@pytest.mark.parametrize("size", [8192, 32768])
@pytest.mark.parametrize("name", ["e2b", "12b-qat"])
@patch("benchmarks.client.fetch")
def test_matrix(fetch, size, name):
    defaults = benchmark_config(DEFAULT_CONFIG)
    path = DEFAULT_CONFIG.with_name(f"{name}-{size}.toml")
    config = benchmark_config(path)
    assert config["l1"] == defaults["l1"]
    client = Client(**config["client"])
    assert "expected" not in client.settings
    instance = {
        "id": client.settings["model"],
        "engine": client.expected["engine"],
        "config": {"context_length": size},
    }
    fetch.return_value = {
        "models": [
            {
                "loaded_instances": [instance],
                "selected_variant": client.expected["variant"],
            }
        ]
    }
    assert client.instance()["id"] == instance["id"]
    instance["config"]["context_length"] = size // 2
    with pytest.raises(ValueError, match="context_length"):
        client.instance()
