import unittest
from unittest.mock import patch

from benchmarks.client import DEFAULT_CONFIG, Client, benchmark_config


class ProfileTests(unittest.TestCase):
    @patch("benchmarks.client.fetch")
    def test_matrix(self, fetch):
        defaults = benchmark_config(DEFAULT_CONFIG)
        for size in (8192, 32768):
            for name in ("e2b", "12b-qat"):
                path = DEFAULT_CONFIG.with_name(f"{name}-{size}.toml")
                config = benchmark_config(path)
                self.assertEqual(config["l1"], defaults["l1"])
                client = Client(**config["client"])
                self.assertNotIn("expected", client.settings)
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
                self.assertEqual(client.instance()["id"], instance["id"])
                instance["config"]["context_length"] = size // 2
                with self.assertRaisesRegex(ValueError, "context_length"):
                    client.instance()
