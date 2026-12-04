"""Turn typed functions into tools an LLM can call (built in 07.02, reused in Modules 08-15).

    @tool
    def get_order_status(order_id: str) -> str:
        '''Look up the shipping status of one order.'''

The decorator builds a Pydantic model from the function signature, so the JSON Schema sent to
the model and the validation of the model's arguments come from the same source of truth.
"""

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ValidationError, create_model

from common.llm.base import Message, ToolCall, ToolSpec


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., Any]

    @property
    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def tool(func: Callable[..., Any]) -> Tool:
    """Decorator: describe a function as a Tool. The docstring's first paragraph is the
    description the model reads, so write it for the model."""
    # include_extras keeps Annotated[str, Field(pattern=..., description=...)] intact, so the
    # constraints and per-argument descriptions reach both the schema and the validation.
    hints = get_type_hints(func, include_extras=True)
    fields: dict[str, Any] = {}
    for name, param in inspect.signature(func).parameters.items():
        annotation = hints.get(name, str)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (annotation, default)
    model = create_model(f"{func.__name__}_args", **fields)
    description = inspect.cleandoc(func.__doc__ or func.__name__).split("\n\n")[0]
    return Tool(func.__name__, description, model, func)


class ToolError(Exception):
    """Raise inside a tool for an expected failure the model should see and handle."""


def execute(tools: Sequence[Tool], call: ToolCall) -> Message:
    """Validate the model's arguments, run the tool, and return the tool-result message.

    Every failure becomes an error message the model can read and recover from, never a crash.
    """
    registry = {t.name: t for t in tools}
    selected = registry.get(call.name)
    if selected is None:
        content = json.dumps(
            {"error": f"unknown tool '{call.name}'", "available": sorted(registry)}
        )
        return Message.tool(content, tool_call_id=call.id, name=call.name)
    try:
        args = selected.args_model.model_validate(call.arguments)
        result = selected.func(**args.model_dump())
        content = result if isinstance(result, str) else json.dumps(result, default=str)
    except ValidationError as err:
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()]
        content = json.dumps({"error": "invalid arguments", "details": problems})
    except ToolError as err:
        content = json.dumps({"error": str(err)})
    return Message.tool(content, tool_call_id=call.id, name=call.name)
