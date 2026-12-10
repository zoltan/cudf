# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every Q1 field, using exact counts/keys and tolerant FLOAT64 sums."""

import json
import math
import pathlib
import sys


def results(path):
    text = pathlib.Path(path).read_text()
    if text.lstrip().startswith("["):
        return [json.loads(text)]
    return [
        d["groups"]
        for line in text.splitlines()
        if (d := json.loads(line)).get("event") == "q1_result"
    ]


expected = results(sys.argv[1])[-1]
for path in sys.argv[2:]:
    actuals = results(path)
    assert actuals, f"No Q1 output: {path}"
    worst = 0
    for actual in actuals:
        assert len(actual) == len(expected), (path, "group count")
        for a, b in zip(actual, expected, strict=True):
            assert a.keys() == b.keys(), (path, "result schema")
            for k, v in b.items():
                if k in ("l_returnflag", "l_linestatus", "count_order"):
                    assert a[k] == v, (path, k, a[k], v)
                else:
                    assert math.isfinite(a[k]) and math.isclose(
                        a[k], v, rel_tol=1e-9, abs_tol=1e-7
                    ), (path, k, a[k], v)
                    worst = max(worst, abs(a[k] - v) / max(1, abs(v)))
    print(
        f"{path}: {len(actuals)} results match; maximum relative error {worst:.3g}"
    )
