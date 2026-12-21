from benchmarks.responses import probe


def answer(item):
    return {
        "output": [item],
        "usage": {"input_tokens": 100, "output_tokens": 5},
        "status": "completed",
    }


def test_round_trip():
    def send(history):
        if len(history) == 1:
            return answer(
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "lookup",
                    "arguments": '{"name":"demo"}',
                }
            )
        assert history[-1] == {"type": "function_call_output", "call_id": "c", "output": "v"}
        return answer({"type": "message", "content": [{"type": "output_text", "text": "v"}]})

    result = probe(send, "test", "demo", "v")
    assert result["final"]
    assert result["steps"][1]["cached"] is None


def test_invalid_args():
    result = probe(
        lambda _: answer(
            {"type": "function_call", "call_id": "c", "name": "lookup", "arguments": "{"}
        ),
        "test",
        "demo",
        "v",
    )
    assert not result["call"]
    assert not result["final"]
