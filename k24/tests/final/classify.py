"""Publish only case identifiers and assertion categories from focused JUnit runs."""

import csv
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

folder = Path(sys.argv[1])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("tree mode arch limit order compiled cause M expected actual".split())
for tree in ("parent", "head"):
    for mode in ("full", "nonzero"):
        cases = ET.parse(folder / f"focus-{tree}-{mode}.xml").findall(".//testcase")
        assert len({c.attrib["name"] for c in cases}) == len(cases) == 12
        counts = Counter()
        for case in cases:
            small, arch, limit, compiled = (
                case.attrib["name"].split("[")[1][:-1].split("-")
            )
            assert int(limit) == {90: 16, 100: 16, 120: 32}[int(arch)]
            order = "small-first" if small == "True" else "large-first"
            cause = "pass"
            m = expected = actual = ""
            assert case.find("skipped") is None and case.find("error") is None
            failure = case.find("failure")
            if failure is not None:
                message = failure.attrib["message"].splitlines()[0]
                cause = "other"
                if message == "AssertionError: assert not [('ll_bf16', 0)]":
                    cause, m, expected, actual = "empty", "0", "no call", "ll_bf16"
                elif calls := re.findall(r"\('(mm|ll_bf16)', (\d+)\)", message):
                    (actual, m), (expected, m2) = calls
                    assert m == m2
                    if compiled == "True" and (
                        (
                            order == "small-first"
                            and m == "40"
                            and actual == "ll_bf16"
                            and expected == "mm"
                        )
                        or (
                            order == "large-first"
                            and m == limit
                            and actual == "mm"
                            and expected == "ll_bf16"
                        )
                    ):
                        cause = "frozen"
                    elif int(m) in (int(limit), int(limit) + 1):
                        cause = "threshold candidate"
            counts[cause] += 1
            writer.writerow(
                [tree, mode, arch, limit, order, compiled, cause, m, expected, actual]
            )
        print(tree, mode, dict(counts), file=sys.stderr)
        if tree == "head":
            assert counts == {"pass": 12}
        else:
            assert counts == {"frozen": 6, ("empty" if mode == "full" else "pass"): 6}
