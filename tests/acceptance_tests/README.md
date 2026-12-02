# Acceptance Tests

The acceptance tests ensure that all the videos which are similar have been marked similar in Hydrus,
and all the videos which are not similar have not been marked similar in Hydrus.

This is different than unit tests, which only test smaller parts of the program.

`test_main_vcr.py` replays the pinned `tests/testdb/fixtures/vcr_cassettes/main.zip`
without extracting into or modifying the submodule. `vcr_fixtures.py` supplements
the historical recording with metadata sizes derived from its verified media bytes,
explicit local-path-unavailable responses, and the extra service read used by EFI.
These are deterministic replay fixtures, not newly recorded Hydrus responses.

The test runs with HTTP prefetch enabled and disabled, checks the exact 15 unique
relationship payloads, then resumes using cached hashes and verifies that no pairs
are submitted again. Recording is disabled, unmatched requests fail, and no live
Hydrus instance or API key is required.
