"""
classify.py — why did each visit happen?  **You design this one.**

Every visit gets one of the five reasons in settings.REASONS:

    on the way to work   stopped on the trip from home to work
    during work          a break from work, near work
    on the way home      stopped on the trip from work to home
    near home            near where they live (weekends, mornings off, evenings)
    other                none of these: an event, shopping, visiting a friend

Nobody told us the reasons. You decide which features matter and where the
cut-offs go, then check your rules against the survey with the scorer
(`python code/check_score.py`). Look at your results on the charts, too: if
"on the way to work" visits show up at 2 p.m., your rules are off.

You start from a baseline that works: it uses only the clock. Run check_score.py
on it first. It agrees with the survey on about 76% of visits, and never says
"other" (0%). To pass you need 85% overall and 60% for every reason. Look at
what it gets wrong (most_confused_with), ask what would tell those visits apart
— usually a place, not a time: d_home, d_work, detour, has_work — change one
thing, and score again.

Keep your cut-offs in named constants at the top of this file, like these, so
they are easy to find and change.
"""

import numpy as np
import pandas as pd

from .settings import (
    DURING_WORK,
    NEAR_HOME,
    ON_THE_WAY_HOME,
    ON_THE_WAY_TO_WORK,
    OTHER,
)

WORK_STARTS_BY = 10.0     # hour: weekday visits before this are the commute in
WORK_ENDS_BY = 15.5       # hour: weekday visits before this are during work
EVENING_ENDS_BY = 19.5    # hour: weekday visits before this are the commute home
NEAR_KM = 1.5             # within this many km of home counts as "near home"
WORK_NEAR_KM = 1.0        # within this many km of work counts as "near work"
AT_WORK_KM = 0.3          # within this many km of work, you've basically arrived
DETOUR_KM = 2.0           # a detour this small or smaller means "on the way"


def classify_visits(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` (from add_features) with a new `reason` column: one of the five
    reasons in settings.REASONS for every row.

    A new DataFrame, same rows in the same order; `visits` is not changed.

    "near home" needs to be close to home, plus either an off-hours time
    (weekend, or early/late in the day) or no saved Work location at all.
    If someone is already essentially at work (very close to the work
    point), that's "during work" no matter the time, even before the usual
    commute cutoff. Otherwise the workday rules go by time-of-day plus
    distance evidence, in order: on the way to work, during work, on the
    way home. Anything left over falls to "other".
    """
    result = visits.copy()
    weekday = result["weekday"]
    hour = result["hour"]
    has_work = result["has_work"]
    d_home = result["d_home"]
    d_work = result["d_work"]
    detour = result["detour"]

    off_hours = (~weekday) | (hour < WORK_STARTS_BY) | (hour >= EVENING_ENDS_BY)
    near_home = (d_home <= NEAR_KM) & (off_hours | ~has_work)
    definitely_at_work = weekday & has_work & (d_work <= AT_WORK_KM)
    on_the_way_to_work = weekday & has_work & (hour < WORK_STARTS_BY) & (detour <= DETOUR_KM)
    during_work = weekday & has_work & (hour < WORK_ENDS_BY) & (d_work <= WORK_NEAR_KM)
    on_the_way_home = weekday & has_work & (hour < EVENING_ENDS_BY) & (detour <= DETOUR_KM)

    result["reason"] = np.select(
        [near_home, definitely_at_work, on_the_way_to_work, during_work, on_the_way_home],
        [NEAR_HOME, DURING_WORK, ON_THE_WAY_TO_WORK, DURING_WORK, ON_THE_WAY_HOME],
        default=OTHER,
    )
    return result
