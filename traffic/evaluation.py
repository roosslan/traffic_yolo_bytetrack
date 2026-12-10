"""Сверка пересечений линий с ручной разметкой видео."""

import csv
import math
from collections import defaultdict
from pathlib import Path

type Label = tuple[str, str]
type Event = tuple[str, str, float]
FIELDS = ("line", "direction", "time_sec")


def read_events(path: Path) -> list[Event]:
    events = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Ожидается заголовок line,direction,time_sec")
        for row in reader:
            try:
                line, direction = row["line"], row["direction"]
                seconds = float(row["time_sec"])
                if not line or not direction or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Некорректная запись CSV, строка {reader.line_num}") from exc
            events.append((line, direction, seconds))
    return events


def write_events(path: Path, events: list[Event]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(sorted(events, key=lambda event: event[2]))


def compare(
    expected: list[Event], detected: list[Event], labels: set[Label], tolerance: float = 0.75
) -> dict[Label, tuple[int, int, int]]:
    """Сопоставляет события один к одному по линии, направлению и времени."""
    groups = []
    for events in (expected, detected):
        grouped: dict[Label, list[float]] = defaultdict(list)
        for line, direction, seconds in events:
            grouped[line, direction].append(seconds)
        groups.append(grouped)
    truth, predictions = groups
    results = {}
    for label in sorted(labels | truth.keys() | predictions.keys()):
        reference = sorted(truth[label])
        observed = sorted(predictions[label])
        i = j = matched = 0
        while i < len(reference) and j < len(observed):
            if observed[j] < reference[i] - tolerance:
                j += 1
            elif reference[i] < observed[j] - tolerance:
                i += 1
            else:
                matched += 1
                i += 1
                j += 1
        results[label] = matched, len(reference) - matched, len(observed) - matched
    return results
