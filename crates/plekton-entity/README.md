# plekton-entity

Domain-agnostic records → heterogeneous entity/relation graph builder with explicit coverage diagnostics.

- **Generic source adapters**: CSV/TSV (`adapters::tabular`) and JSONL/NDJSON (`adapters::jsonl`) driven by an explicit field-to-entity/relation mapping (`TabularConfig`) with required domain namespacing (`<domain>:<kind>:<value>`). An unknown key in the mapping is refused.
- **Bounded ingestion & honest diagnostics**: enforces `max_records` and `max_entities` budgets, counts skipped/malformed lines, mapped parts that were not found or not used (`parts_skipped`) and unresolved references instead of silently dropping them.
- **Cross-domain temporal joins (`join`)**: windowed `co_occurs_with` and `same_identifier` joins with pre-allocation edge budgets (`MAX_EDGES`) and time-base compatibility checks.
- **Tumbling live windows (`live`)**, **Graphviz DOT export (`dot`)**, and **PyTorch Geometric `HeteroData` export (`hetero`, schema `plekton.hetero-graph/v1`)**.

Limits to know:

- One pass reads at most 256 MiB (`MAX_INPUT_BYTES`). This bound is fixed, so split a larger input.
- A quoted CSV field that runs over lines must be followed by the delimiter or the end of the line. If not, the record is skipped and its lines are counted as `unclosed quote`.
- A JSONL id keeps every digit of an integer. A JSONL attribute beyond 64 bits is rounded to a float: write it as a string to keep it exact.
- A live window refuses more than `max_entities` distinct entities when it closes. While it is open, it counts mentions, repeats included, and refuses more than twice that number.
- A join edge takes about 1 kB, so a join at `MAX_EDGES` needs about 5 GB.
