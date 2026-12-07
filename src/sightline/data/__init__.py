"""Data for every source dataset: download, ingest, and the shared tracking table.

`tracks` and `summary` are shared; each dataset has its own subpackage (`soccertrack`,
`dfl`) whose ingest writes the same tracking table. See `datasets` for where files live.
"""
