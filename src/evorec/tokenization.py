"""Part 4, Section 3: turn a behavior log into tokens, and keep the future out of the inputs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RequestContext:
    """Known when the request arrives. May be used to predict the current step."""

    ts: float
    device: str = "unknown"
    weekend: bool = False


@dataclass(frozen=True)
class Outcome:
    """Known only after the action. May be used from the next step on."""

    minutes: float
    sessions: int
    finished: bool
    thumbs_up: bool = False
    trailer_seen: bool = False


@dataclass(frozen=True)
class Token:
    title: str
    request: RequestContext
    outcome: Outcome


@dataclass(frozen=True)
class RawEvent:
    ts: float
    title: str
    action: str  # "play", "trailer", "thumbs_up", "hover"
    value: float = 0.0
    device: str = "unknown"
    weekend: bool = False


def tokenize(
    events: Iterable[RawEvent],
    runtime: dict[str, float] | None = None,
    finish_share: float = 0.9,
) -> list[Token]:
    """Merge adjacent actions on the same title into one token and drop noise.

    A run without any play (e.g., a 2-second hover) produces no token. A run is broken only by
    an action that counts, so a hover on another title does not split two plays.

    Byte pair encoding is lossless and this is not: the merge keeps total minutes, the number of
    sittings, and the type of engagement, and it forgets how the minutes were divided. ``finished``
    counts all minutes on the title so far, also those of earlier tokens.
    """
    runtime = runtime or {}
    useful = sorted((e for e in events if e.action != "hover"), key=lambda e: e.ts)
    runs: list[list[RawEvent]] = []
    for e in useful:
        if runs and runs[-1][0].title == e.title:
            runs[-1].append(e)
        else:
            runs.append([e])

    tokens = []
    watched: dict[str, float] = {}
    for run in runs:
        plays = [e for e in run if e.action == "play"]
        if not plays:
            continue
        minutes = float(sum(e.value for e in plays))
        watched[run[0].title] = watched.get(run[0].title, 0.0) + minutes
        total = runtime.get(run[0].title)
        tokens.append(
            Token(
                title=run[0].title,
                request=RequestContext(run[0].ts, run[0].device, run[0].weekend),
                outcome=Outcome(
                    minutes=minutes,
                    sessions=len(plays),
                    finished=total is not None and watched[run[0].title] >= finish_share * total,
                    thumbs_up=any(e.action == "thumbs_up" for e in run),
                    trailer_seen=any(e.action == "trailer" for e in run),
                ),
            )
        )
    return tokens


@dataclass(frozen=True)
class TrainingStep:
    """Inputs and label for one prediction. ``history`` never contains the current outcome."""

    history: tuple[Token, ...]
    request: RequestContext
    label: str


def training_steps(tokens: Sequence[Token]) -> list[TrainingStep]:
    """Pair the outcomes of steps 1..t-1 with the request-time features of step t."""
    return [
        TrainingStep(tuple(tokens[:t]), tokens[t].request, tokens[t].title)
        for t in range(1, len(tokens))
    ]


def merge_log(
    events: pd.DataFrame,
    runtime: np.ndarray,
    finish_share: float = 0.9,
    break_at: Sequence[float] = (),
    within_request: bool = False,
) -> pd.DataFrame:
    """Vectorized ``tokenize`` for a full event table. One row per token, sorted by time.

    ts:       first action in the run, which is when the member chose the title
    end_ts:   when the last play ended, which is when the outcome becomes known
    break_at: times that no run may cross. Pass every train/test cutoff. Otherwise a film that
              was started before the cutoff and finished after it carries its final minutes, and
              thus the future, into the training data.
    within_request: close the token when the member comes back later. The article merges Toby's
              Tuesday and Wednesday sittings of Mystery A, which is right for reading a finished
              log. It is wrong for features. If a member resumes a title now, a token that spans
              both visits has not ended yet, so the first visit would vanish from the history
              exactly when the member is about to play the title again. Models use True.

    ``finished`` counts all minutes of the member on the title so far, not only this token.
    """
    e = events[events["type"] != "hover"].sort_values(["user_id", "ts"], kind="stable")
    period = np.searchsorted(np.sort(np.asarray(break_at, float)), e["ts"], side="right")
    new_run = (
        (e["user_id"] != e["user_id"].shift())
        | (e["item_id"] != e["item_id"].shift())
        | (np.diff(period, prepend=0) != 0)
    )
    if within_request:
        new_run |= e["request_id"] != e["request_id"].shift()
    is_play = e["type"] == "play"
    g = e.assign(
        run=new_run.cumsum(),
        play_minutes=e["value"].where(is_play, 0.0),
        end=e["ts"] + e["value"].where(is_play, 0.0) / 60,
        is_play=is_play,
        thumbs=e["type"] == "thumbs_up",
        trailer=e["type"] == "trailer",
    ).groupby("run", sort=False)
    out = g.agg(
        user_id=("user_id", "first"),
        item_id=("item_id", "first"),
        ts=("ts", "first"),
        end_ts=("end", "max"),
        device=("device", "first"),
        source=("source", "first"),
        minutes=("play_minutes", "sum"),
        sessions=("is_play", "sum"),
        thumbs_up=("thumbs", "any"),
        trailer_seen=("trailer", "any"),
    )
    out = out[out["sessions"] > 0]
    so_far = out.groupby(["user_id", "item_id"])["minutes"].cumsum()
    out["finished"] = so_far.to_numpy() >= finish_share * runtime[out["item_id"].to_numpy()]
    return out.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)
