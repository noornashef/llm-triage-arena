"""The three fields every classifier must return. Read this before using it."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool


class Route(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    department: Literal["docking", "cargo", "medical", "security", "unknown"]
    priority: Literal["normal", "urgent", "emergency"]
    needs_clarification: StrictBool
