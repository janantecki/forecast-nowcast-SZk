# Learning Progress

## Pending decision
Decision: join key for SZk in Power BI after the October DST change. Stage: awaiting reasoning.
- Context: Power BI semantic model drops the tz of datetime columns, so the two 02:00 hours of 2026-10-25 collide.
- Option in working tree (uncommitted, AI-proposed): publish `datetime_timezone` as an offset string; requires one-off migration of 2026-09/2026-10 files in xoog_operator (local creds read-only; script in session scratchpad).
- Alternative surfaced by AI: keep `datetime_timezone` as datetime (like BPKD parquet) and join on `ID`, which in SZk already equals the offset string; no migration.
- Learner: SZk forecast is joined in Power BI with PSE SZk (pse.PL_StanZakontraktowania_scraper, JSON; there `datetime_timezone` is an offset string, verified).
- Learner: PSE-side `datetime_timezone` is a General date (datetime) in Power BI, used on the x axis and as the relationship key.
- Verified (2026-10-26, raw Mongo): JSON collections (PSE SK, BPKD) store dtz as offset string; parquet files (BPKD, our SZk forecast) store timestamp[ns, tz=Europe/Warsaw]. Our Mongo file today = same as BPKD parquet; the uncommitted change would make it like the JSON collections.
- Learner (correction): the chart's x axis is `datetime_timezone` from pse.PL_bpkd_scraper (JSON, string). Learner proposes: change only our published `datetime_timezone` to string; BPKD parquet untouched.
- Open conditions flagged by AI: type of BPKD dtz column in the model (text vs date), type/route of the PSE SK relationship, DST-day sort order of a text axis.
- Learner checked Power BI: relationship forecast<->BPKD is 1:1 on `datetime_timezone` (General date in our forecast). BPKD and PSE SK tables have `datetime_timezone` (General date, axis) AND `datetime_timezone_key` (text with offset, relationship).
- Learner proposes: create `datetime_timezone_key` in our model too and make the 1:1 relationship on it.
- Verified: `datetime_timezone_key` does not exist in Mongo (BPKD, SK JSON) -> built in the dataflow. Our `ID` already equals the offset string.
- Learner proposes quick fix: Power BI 1:1 relationship BPKD `datetime_timezone_key` <-> our `ID` (no new column, no Python change). Location of BPKD key creation still unknown (not in Desktop Power Query).
- AI flagged: exact text format must match (unverified, needs Power BI); ID is also PyXoog merge key (coupling).
- Stage: Implementation checkpoint, learner chose Discuss (awaiting their questions). Scope: revert uncommitted string change in post_process.py, production.py, tests/test_post_process.py, README.md to 3137dd9; no commit, no migration. Proposed addition (AI): keep DST test asserting 100 unique ID with distinct 02:00 offsets.

## Timezones and DST keys
- Demonstrated: learner applied the key-vs-axis separation by spotting the existing `datetime_timezone_key` (text) / `datetime_timezone` (date) pattern in BPKD and PSE SK and proposing the same for the forecast table.
- Introduced: tz-aware joins compare instants, so they survive DST in Python; a datetime without tz repeats 02:00 on the October change day.
- Introduced: a relationship key must have the same type on both sides and be unique on the "one" side; join key and axis value can be different columns.
- Introduced: BPKD scraper stores `datetime_timezone` as string in the JSON collection and as tz-aware timestamp in the parquet file; parquet `ID` = dtz string + exec string.
