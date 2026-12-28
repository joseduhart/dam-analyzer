"""Experimental groups: which channels of which monitors belong to which group."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .dam_io import N_CHANNELS, animal_id

# Optional descriptive fields of each group, copied to every row of the results file.
INFO_FIELDS = ("genotype", "sex", "diet")

_ID_RE = re.compile(r"^M(\d+)C(\d+)$")


def parse_channel_spec(spec: str) -> list[int]:
    """``"1-16, 20, 22-24"`` -> ``[1..16, 20, 22, 23, 24]`` (validated, 1..32)."""
    channels: list[int] = []
    for part in re.split(r"[,\s;]+", spec.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"Invalid channel specification {part!r}")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        if lo > hi:
            raise ValueError(f"Invalid range {part!r}")
        channels.extend(range(lo, hi + 1))
    bad = [c for c in channels if not 1 <= c <= N_CHANNELS]
    if bad:
        raise ValueError(f"Channels must be between 1 and {N_CHANNELS} (got {bad[0]})")
    return sorted(set(channels))


def channels_to_spec(channels: list[int]) -> str:
    """Inverse of :func:`parse_channel_spec`: ``[1,2,3,5]`` -> ``"1-3, 5"``."""
    chs = sorted(set(channels))
    parts: list[str] = []
    i = 0
    while i < len(chs):
        j = i
        while j + 1 < len(chs) and chs[j + 1] == chs[j] + 1:
            j += 1
        parts.append(str(chs[i]) if i == j else f"{chs[i]}-{chs[j]}")
        i = j + 1
    return ", ".join(parts)


def split_animal_id(aid: str) -> tuple[int, int]:
    m = _ID_RE.match(aid)
    if not m:
        raise ValueError(f"Invalid animal id {aid!r}")
    return int(m.group(1)), int(m.group(2))


class GroupSet:
    """Ordered mapping group name -> list of animal ids (``M082C01``...).

    A channel can belong to at most one group. Channels that are in no group are
    simply not analysed.
    """

    def __init__(self) -> None:
        self._groups: dict[str, list[str]] = {}
        self.info: dict[str, dict[str, str]] = {}  # group -> {genotype, sex, diet}

    # --- editing -----------------------------------------------------------
    def add(self, group: str, monitor: int, channels: list[int]) -> None:
        group = group.strip()
        if not group:
            raise ValueError("Group name cannot be empty")
        new_ids = [animal_id(monitor, c) for c in channels]
        for aid in new_ids:
            owner = self.group_of(aid)
            if owner is not None:
                raise ValueError(f"{aid} is already in group {owner!r}" + (" (duplicate in the same group)" if owner == group else ""))
        self._groups.setdefault(group, []).extend(new_ids)

    def add_spec(self, group: str, monitor: int, spec: str) -> None:
        self.add(group, monitor, parse_channel_spec(spec))

    def remove_group(self, group: str) -> None:
        self._groups.pop(group, None)

    def clear(self) -> None:
        self._groups.clear()

    # --- queries -----------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._groups)

    def __len__(self) -> int:
        return len(self._groups)

    def ids(self, group: str) -> list[str]:
        return list(self._groups[group])

    def animals(self) -> list[str]:
        """All grouped animal ids, in group order."""
        return [a for g in self._groups.values() for a in g]

    def group_of(self, aid: str) -> str | None:
        for name, ids in self._groups.items():
            if aid in ids:
                return name
        return None

    def info_of(self, group: str, field: str) -> str:
        """Descriptive field of a group ("" if not given)."""
        return self.info.get(group, {}).get(field, "")

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for name, ids in self._groups.items():
            for aid in ids:
                mon, ch = split_animal_id(aid)
                rows.append((aid, mon, ch, name))
        return pd.DataFrame(rows, columns=["animal_id", "monitor", "channel", "group"])

    def spec_rows(self) -> list[tuple[str, int, str]]:
        """(group, monitor, channel spec) rows, e.g. for filling an editing table."""
        rows = []
        for name, ids in self._groups.items():
            by_mon: dict[int, list[int]] = {}
            for aid in ids:
                mon, ch = split_animal_id(aid)
                by_mon.setdefault(mon, []).append(ch)
            for mon in sorted(by_mon):
                rows.append((name, mon, channels_to_spec(by_mon[mon])))
        return rows

    # --- persistence -------------------------------------------------------
    def save_json(self, path: str | Path) -> None:
        info = {g: self.info[g] for g in self._groups if any(self.info.get(g, {}).values())}
        data = {"version": 1, "groups": self._groups, "info": info}
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "GroupSet":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        gs = cls()
        for name, ids in data["groups"].items():
            for aid in ids:
                mon, ch = split_animal_id(aid)
                gs.add(name, mon, [ch])
        for name, fields in data.get("info", {}).items():  # absent in files saved before v0.2.0
            gs.info[name] = {f: str(fields.get(f, "")) for f in INFO_FIELDS}
        return gs
