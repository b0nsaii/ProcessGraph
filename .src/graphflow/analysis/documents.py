"""Loading of JSON activity documents from disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class ActivityDocument:
    """A single activity record (graph node instance)."""

    document_id: str
    activity: str
    title: str
    start: datetime
    end: datetime
    depends_on: tuple[str, ...]
    project_id: str | None = None

    REQUIRED_FIELDS = ("document_id", "activity", "start_time", "end_time")

    @classmethod
    def from_json(cls, payload: dict) -> ActivityDocument:
        missing = [f for f in cls.REQUIRED_FIELDS if f not in payload]
        if missing:
            raise ValueError(f"missing fields {missing}")
        start = datetime.fromisoformat(payload["start_time"])
        end = datetime.fromisoformat(payload["end_time"])
        if end < start:
            raise ValueError("end_time before start_time")
        return cls(
            document_id=str(payload["document_id"]),
            activity=str(payload["activity"]),
            title=str(payload.get("title", payload["activity"])),
            start=start,
            end=end,
            depends_on=tuple(payload.get("depends_on", ())),
            project_id=payload.get("project_id"),
        )

    @property
    def duration_days(self) -> float:
        return (self.end - self.start).total_seconds() / SECONDS_PER_DAY


class DocumentRepository:
    """Reads every ``*.json`` file of a directory; invalid files are reported, not fatal."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.issues: list[str] = []

    def load(self) -> list[ActivityDocument]:
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Document directory '{self.directory}' does not exist")
        self.issues.clear()
        documents = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                documents.append(ActivityDocument.from_json(json.loads(path.read_text(encoding="utf-8"))))
            except (ValueError, json.JSONDecodeError) as exc:
                self.issues.append(f"{path.name}: {exc}")
        if not documents:
            raise ValueError(f"No valid documents found in '{self.directory}'")
        return documents
