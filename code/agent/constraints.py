"""Constraints stated in the request text, parsed deterministically.

Shared caps: "The shared cap covers ad_135 and ad_136 together. The shared cap
published and effective on 2026-09-29 was $133. The shared cap published and
effective on 2026-10-05 is $110." The value in force is the latest one effective
on or before `as_of`; a value effective later is not usable today. These caps bind
the allocator and are checked by the verifier exactly like database caps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from agent.data import Request

_COVERS = re.compile(r"shared cap covers ((?:ad_\d+)(?:(?:,\s*|,?\s+and\s+)ad_\d+)+) together", re.I)
_VALUE = re.compile(r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)", re.I)


@dataclass(frozen=True)
class SharedCap:
    ad_ids: frozenset[str]
    cap_usd: float
    effective_on: date
    source_id: str          # the request itself is the source of this constraint

    @property
    def label(self) -> str:
        return " and ".join(sorted(self.ad_ids))


def shared_caps(req: Request) -> list[SharedCap]:
    covers = _COVERS.search(req.question)
    if not covers:
        return []
    ad_ids = frozenset(re.findall(r"ad_\d+", covers.group(1)))
    values = [(date.fromisoformat(d), float(v)) for d, v in _VALUE.findall(req.question)]
    in_force = [(d, v) for d, v in values if d <= req.as_of]
    if not in_force:
        return []
    effective_on, cap = max(in_force)
    return [SharedCap(ad_ids, cap, effective_on, req.case_id)]
