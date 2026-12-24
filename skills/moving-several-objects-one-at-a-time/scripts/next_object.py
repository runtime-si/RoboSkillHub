# SPDX-License-Identifier: Apache-2.0
"""Keep the account of several objects that each go somewhere, and name the one to move next."""

import json
from typing import TypedDict

from gap import NodeContext

IN_PLACE = {"inside": ("in",), "outside": ("beside", "away")}
"""What ``locating-tabletop-targets`` says of an object that is where its goal wants it."""
DELIVERED = {"placed": "placed", "fell_in_place": "dropped_in"}
"""How a pick-and-place loop ends with the object in place, and what the account calls it."""


class Output(TypedDict):
    route: str
    item: str
    subject: str
    target_json: str
    container_json: str
    goal: str
    ledger_json: str
    report_json: str
    remaining: int
    left_exit: str
    left_position: dict
    left_reason: str
    right_exit: str
    right_position: dict
    right_reason: str
    look_exit: str
    look_place: str
    look_reason: str


def _arms(item: dict, arm: str) -> list:
    """The arms an item is handed to, turn after turn."""
    named = item.get("arm") or arm
    return [named] if isinstance(named, str) else list(named)


def _begin(items: list, arm: str) -> dict:
    names = [item.get("name") for item in items]
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("every item needs a name of its own")
    for item in items:
        if item.get("goal", "inside") not in IN_PLACE:
            raise ValueError(f"{item['name']}: goal is inside or outside")
        if not isinstance(item.get("target"), dict) or not isinstance(item.get("container"), dict):
            raise ValueError(f"{item['name']}: target and container describe what they look like")
        if not all(a in ("left", "right") for a in _arms(item, arm)) or not _arms(item, arm):
            raise ValueError(f"{item['name']}: arm is left, right or a list of them")
    return {
        "turn": 0,
        "last": None,
        "order": names,
        "items": {
            item["name"]: {
                "status": "pending",
                "arms": _arms(item, arm),
                "turns": 0,
                "position": {},
                "look_again": False,
                "seen_since": True,
                "events": [],
            }
            for item in items
        },
    }


def _account(ledger, items, turns, look_again, moved, looked):
    """Enter how the last move or look ended."""
    last = ledger["last"]
    if not last:
        return
    name = last["item"]
    entry, wanted = ledger["items"][name], items[name]
    event = {"turn": ledger["turn"], "kind": last["kind"]}
    if last["kind"] == "move":
        ended, position, reason = moved[last["arm"]]
        event.update(arm=last["arm"], ended=ended, reason=reason)
        if position:
            entry["position"] = position
        if ended in DELIVERED:
            entry.update(status=DELIVERED[ended], seen_since=True)
            for other, state in ledger["items"].items():
                # What already lies in the same container may have been pushed by this one.
                same = items[other]["container"].get("name") == wanted["container"].get("name")
                if look_again and other != name and same and state["status"] in DELIVERED.values():
                    state["look_again"] = True
        else:
            # The others first: one of them may be what was in the way.
            ledger["order"].remove(name)
            ledger["order"].append(name)
            if entry["turns"] >= turns:
                entry["status"] = "left"
    else:
        ended, place, reason = looked
        event.update(ended=ended, place=place, reason=reason)
        entry["look_again"] = False
        if ended in ("located", "ambiguous") and place:
            if place in IN_PLACE[wanted.get("goal", "inside")]:
                entry["seen_since"] = True
            else:
                # Something moved it. It is moved again while turns are left.
                entry["status"] = "pending" if entry["turns"] < turns else "left"
        else:
            # Hidden, for example under what came after it: left as it was, and said so.
            entry["seen_since"] = False
    entry["events"].append(event)


def run(
    ctx: NodeContext,
    items_json: str,
    ledger_json: str = "",
    turns: int = 2,
    arm: str = "left",
    look_again: bool = True,
    left_exit: str = "",
    left_position: dict | None = None,
    left_reason: str = "",
    right_exit: str = "",
    right_position: dict | None = None,
    right_reason: str = "",
    look_exit: str = "",
    look_place: str = "",
    look_reason: str = "",
) -> Output:
    """Enter how the last step ended, then name the next: a look, a move by one arm, or the end.

    ``items_json`` lists what to move: ``name``, ``target`` and ``container`` (what each looks
    like, for ``locating-tabletop-targets``), ``goal`` (``inside`` or ``outside``) and optionally
    ``arm``: one arm, or a list of which each turn takes the next, so that an object the first
    arm does not reach goes to the other. ``ledger_json`` is this skill's own last output, empty
    at the start. One object is handed out at most ``turns`` times. ``left_*`` and ``right_*`` say how the pick-and-place
    loop of that arm ended and where it last saw the object, ``look_*`` what a single look at
    an object delivered earlier found. With ``look_again``, every delivery into a container is
    followed by one look at each object that was already in it.
    """
    listed = json.loads(items_json)
    items = {item.get("name"): item for item in listed}
    if ledger_json:
        ledger = json.loads(ledger_json)
        moved = {
            "left": (left_exit, left_position or {}, left_reason),
            "right": (right_exit, right_position or {}, right_reason),
        }
        _account(ledger, items, turns, look_again, moved, (look_exit, look_place, look_reason))
    else:
        ledger = _begin(listed, arm)
    ledger["turn"] += 1
    states = ledger["items"]
    again = next((n for n in ledger["order"] if states[n]["look_again"]), None)
    pending = [n for n in ledger["order"] if states[n]["status"] == "pending"]
    name = again or (pending[0] if pending else "")
    if again:
        route = "look"
        ledger["last"] = {"item": name, "kind": "look"}
    elif pending:
        states[name]["turns"] += 1
        # The first arm named takes the first turn, the next one the next.
        route = states[name]["arms"][(states[name]["turns"] - 1) % len(states[name]["arms"])]
        ledger["last"] = {"item": name, "kind": "move", "arm": route}
    else:
        done = all(state["status"] in DELIVERED.values() for state in states.values())
        route = "all_placed" if done else "some_left"
        ledger["last"] = None
    wanted = items.get(name, {})
    report = [
        {
            "name": n,
            "status": state["status"],
            "turns": state["turns"],
            "seen_since": state["seen_since"],
            "position": state["position"],
            "last": state["events"][-1] if state["events"] else {},
        }
        for n, state in states.items()
    ]
    return {
        "route": route,
        "item": name,
        "subject": f"{name}#{states[name]['turns']}" if name else "",
        "target_json": json.dumps(wanted.get("target", {})),
        "container_json": json.dumps(wanted.get("container", {})),
        "goal": wanted.get("goal", "inside"),
        "ledger_json": json.dumps(ledger),
        "report_json": json.dumps(report),
        "remaining": len(pending) - (0 if again or not pending else 1),
        "left_exit": "",
        "left_position": {},
        "left_reason": "",
        "right_exit": "",
        "right_position": {},
        "right_reason": "",
        "look_exit": "",
        "look_place": "",
        "look_reason": "",
    }
