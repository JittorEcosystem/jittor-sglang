# Upstream guide

Upstream: https://github.com/sgl-project/sglang @ `160adb6db98d1820256d8df8964f040704f0d21b` (v0.5.23).

- The official tests live in the upstream checkout (`tests/` or `test/`); run them the
  upstream way;
- No upstream snapshot is vendored here: `upstream/lock.json` fixes the source and
  `support/upstream-suites.json` records runnable selections; see `upstream/README.md`
  for why;
- Failures are recorded as upstream defects here, never worked around.
