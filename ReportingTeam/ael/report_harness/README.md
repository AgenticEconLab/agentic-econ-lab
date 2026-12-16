# Diagnosing numerical matches

Use `check_consistency` for the existing verdict. Call `diagnose_matches` separately when reviewing why a number passed or which other fields could have supplied it. Neither call needs an LLM. Pipeline output and configuration are unchanged.

```python
from ReportingTeam.ael.report_harness import check_consistency, diagnose_matches

artifacts = {
    "baseline": {"estimate": 0.065272},
    "adjusted": {"estimate": 0.080862},
    "rural": {"ci_low": 0.065282},
}
text = "The adjusted coefficient is 0.0653."
assert check_consistency(text, artifacts).verdict == "consistent"
row, = diagnose_matches(text, artifacts)
assert row.ambiguous
assert len(row.candidates) == 2
for candidate in row.candidates:
    for loc in candidate.locations:
        print(candidate.match, candidate.matched_value, loc.source, loc.pointer)
```

```text
rounding 0.065272 baseline /estimate
rounding 0.065282 rural /ci_low
```

Both values round to the printed number. Neither is the adjusted estimate. Review the source fields before drawing a conclusion about what the sentence claims. Even a unique numerical match can refer to the wrong field.

## Contract

- Inputs and `small_int_floor` follow `check_consistency`. Materialize iterators before reusing them across calls.
- Each non-exempt number yields one row in text order. `offset` is a zero-based character index into the original string. An unmatched number has zero candidates. An empty report has zero rows.
- One candidate represents one distinct pool value. Its strongest applicable rule is recorded. Order is exact, rounding, significant figures, then percent scaling, with ascending numeric value within each rule. The legacy check retains its own tie selection. The first candidate need not be its selected value.
- `row.ambiguous` is a Python property equivalent to `len(row.candidates) > 1`. It is not serialized by `model_dump()`. One value found in several fields has several locations and remains a single candidate.
- Locations are ordered by artifact name, JSON Pointer and key flag. An empty pointer denotes the root. For JSON objects, decode ~1 as slash and ~0 as tilde. With `is_key=True` the number comes from the member name. For ranges or titles the pointer identifies the containing string. Unnamed artifacts use positional labels such as `artifact[0]`.
- The diagnostic indexes locations and scans all distinct values even after an exact match. It can use substantially more time and memory than the default check. Use it on selected reports and treat the returned source names, paths and values as potentially sensitive.

Run `python -m pytest tests/unit/test_match_diagnostics.py -q` from the repository root.
