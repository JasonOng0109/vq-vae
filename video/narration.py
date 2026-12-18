"""Parse video/script.md, fill placeholders, and time subtitle lines.

No rendering and no third-party imports, so tests run fast.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT = Path(__file__).with_name("script.md")
WORDS_PER_SECOND = 2.5
MAX_WORDS = 20
PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\}\}")
_SCENE = re.compile(r"^## Scene (\d+): (\w+)\s*$")


@dataclass
class Scene:
    number: int
    name: str
    source: str = ""
    visual: str = ""
    lines: list[str] = field(default_factory=list)


def parse(text: str) -> tuple[list[Scene], list[str]]:
    """Return the scenes and the placeholder IDs listed under `## Placeholders`."""
    scenes: list[Scene] = []
    listed: list[str] = []
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if m := _SCENE.match(line):
            scenes.append(Scene(int(m[1]), m[2]))
            section = "scene"
        elif line.startswith("## "):
            section = "placeholders" if line == "## Placeholders" else None
        elif section == "scene":
            if line.startswith("Source:"):
                scenes[-1].source = line.removeprefix("Source:").strip()
            elif line.startswith("Visual:"):
                scenes[-1].visual = line.removeprefix("Visual:").strip()
            elif line.startswith("- "):
                scenes[-1].lines.append(line[2:].strip())
        elif section == "placeholders" and line.startswith("- "):
            listed += PLACEHOLDER.findall(line.split(":", 1)[0])
    return scenes, listed


def load(path: Path = SCRIPT) -> tuple[list[Scene], list[str]]:
    return parse(path.read_text())


def word_count(line: str) -> int:
    return len(line.split())


def placeholders_in(line: str) -> list[str]:
    return PLACEHOLDER.findall(line)


def fill(line: str, values: dict[str, str]) -> str:
    """Replace each `{{ID.key}}` with `values[ID.key]`. A missing value raises KeyError."""
    return PLACEHOLDER.sub(lambda m: str(values[m[1]]), line)


def line_seconds(line: str, wps: float = WORDS_PER_SECOND) -> float:
    """Duration of one subtitle line with no voice."""
    return max(word_count(line), 1) / wps


def timings(durations: list[float], gap: float = 0.3, start: float = 0.0) -> list[tuple[float, float]]:
    """(start, end) of each line. Lines follow each other with `gap` seconds between."""
    out = []
    t = start
    for d in durations:
        out.append((t, t + d))
        t += d + gap
    return out


LEAD, TAIL = 0.6, 0.9  # seconds before the first line and after the last line of a scene


def layout(durations: dict[str, list[float]]) -> dict[str, dict]:
    """Per scene: line spans (scene time), total length, and offset of the scene in the video."""
    out, offset = {}, 0.0
    for name, durs in durations.items():
        spans = timings(durs, start=LEAD)
        total = (spans[-1][1] if spans else LEAD) + TAIL
        out[name] = {"spans": spans, "duration": total, "offset": offset}
        offset += total
    return out
