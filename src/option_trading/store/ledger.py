"""Durable trade log and position state.

Two files, deliberately separate:
  * trades.jsonl - append-only event log. Never rewritten, so an interrupted
    write can never destroy trade history.
  * positions.json - current open positions, rewritten atomically on change so
    a restart resumes with the same book rather than an empty one.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..models import Leg, OptionType, Position, PositionStatus, Side

log = logging.getLogger(__name__)


def _encode(value: Any) -> Any:
    if isinstance(value, datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, date):
        return {"__date__": value.isoformat()}
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, dict):
        if "__datetime__" in value:
            return datetime.fromisoformat(value["__datetime__"])
        if "__date__" in value:
            return date.fromisoformat(value["__date__"])
    return value


def leg_to_dict(leg: Leg) -> dict:
    data = asdict(leg)
    data["expiry"] = leg.expiry.isoformat()
    data["option_type"] = leg.option_type.value
    data["side"] = leg.side.value
    return data


def leg_from_dict(data: dict) -> Leg:
    return Leg(
        underlying=data["underlying"],
        expiry=date.fromisoformat(data["expiry"]),
        strike=float(data["strike"]),
        option_type=OptionType(data["option_type"]),
        side=Side(data["side"]),
        lots=int(data["lots"]),
        lot_size=int(data["lot_size"]),
        entry_price=float(data.get("entry_price", 0.0)),
        exit_price=float(data.get("exit_price", 0.0)),
    )


def position_to_dict(position: Position) -> dict:
    return {
        "id": position.id,
        "strategy": position.strategy,
        "underlying": position.underlying,
        "expiry": position.expiry.isoformat(),
        "legs": [leg_to_dict(leg) for leg in position.legs],
        "opened_at": position.opened_at.isoformat(),
        "entry_underlying": position.entry_underlying,
        "net_debit": position.net_debit,
        "target_pct": position.target_pct,
        "stop_pct": position.stop_pct,
        "status": position.status.value,
        "closed_at": position.closed_at.isoformat() if position.closed_at else None,
        "exit_reason": position.exit_reason,
        "realized_pnl": position.realized_pnl,
        "entry_costs": position.entry_costs,
        "exit_costs": position.exit_costs,
        "meta": position.meta,
    }


def position_from_dict(data: dict) -> Position:
    return Position(
        id=data["id"],
        strategy=data["strategy"],
        underlying=data["underlying"],
        expiry=date.fromisoformat(data["expiry"]),
        legs=[leg_from_dict(leg) for leg in data["legs"]],
        opened_at=datetime.fromisoformat(data["opened_at"]),
        entry_underlying=float(data["entry_underlying"]),
        net_debit=float(data["net_debit"]),
        target_pct=float(data.get("target_pct", 50.0)),
        stop_pct=float(data.get("stop_pct", 50.0)),
        status=PositionStatus(data.get("status", "OPEN")),
        closed_at=datetime.fromisoformat(data["closed_at"]) if data.get("closed_at") else None,
        exit_reason=data.get("exit_reason", ""),
        realized_pnl=float(data.get("realized_pnl", 0.0)),
        entry_costs=float(data.get("entry_costs", 0.0)),
        exit_costs=float(data.get("exit_costs", 0.0)),
        meta=data.get("meta", {}),
    )


class Ledger:
    def __init__(self, state_dir: str | Path) -> None:
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trades_path = self.dir / "trades.jsonl"
        self.positions_path = self.dir / "positions.json"

    # ---- event log -----------------------------------------------------

    def append_event(self, event_type: str, payload: dict) -> None:
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": event_type,
            **payload,
        }
        with self.trades_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_encode) + "\n")

    def record_open(self, position: Position) -> None:
        self.append_event("OPEN", {"position": position_to_dict(position)})

    def record_close(self, position: Position) -> None:
        self.append_event("CLOSE", {"position": position_to_dict(position)})

    def events(self) -> list[dict]:
        if not self.trades_path.exists():
            return []
        out = []
        for line in self.trades_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("Skipping malformed ledger line")
        return out

    def closed_positions(self) -> list[Position]:
        return [
            position_from_dict(event["position"])
            for event in self.events()
            if event.get("event") == "CLOSE" and "position" in event
        ]

    # ---- position state ------------------------------------------------

    def save_positions(self, positions: list[Position]) -> None:
        payload = [position_to_dict(p) for p in positions]
        tmp = self.positions_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.positions_path)

    def load_positions(self) -> list[Position]:
        if not self.positions_path.exists():
            return []
        try:
            payload = json.loads(self.positions_path.read_text(encoding="utf-8"))
            return [position_from_dict(item) for item in payload]
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            log.error("Could not read open positions (%s); starting with an empty book", exc)
            return []
