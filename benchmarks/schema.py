"""Small shared subset of JSON Schema for the synthetic tools."""


def schema(fields):
    return {
        "type": "object",
        "required": list(fields),
        "additionalProperties": False,
        "properties": {name: {"type": kind} for name, kind in fields.items()},
    }


def definitions(tools):
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": schema(spec["fields"]),
            },
        }
        for name, spec in tools.items()
    ]


def matches(args, fields):
    types = {"string": str, "object": dict}
    return (
        isinstance(args, dict)
        and args.keys() == fields.keys()
        and all(isinstance(args[k], types[t]) and args[k] for k, t in fields.items())
    )
