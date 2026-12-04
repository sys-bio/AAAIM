# Tests and offline checks

The selected CPU encoder fixture and `tests/test_public_rrf_grounded.py`
passed with **107 passed and one skipped**. The skipped test is the
opt-in synthetic full-catalog test controlled by
`AAAIM_TEST_FULL_CATALOG`. The separate production regression performed
the full-catalog documented native May dry run and the 969-reaction
CPU replay. The pytest environment reported an existing AnyIO
deprecation warning.

Covered public behavior includes native SBML, DataFrame and CSV
handoff, missing labels and compound mappings, ambiguous identity
conflict, local and malformed EC evidence, missing or unrelated
enzyme evidence, species-only and combined scope, output and SBML
write behavior, request identity, mocked candidate selection,
abstention and provider failures. Passing the removed resource
argument raises the standard constructor error.

The first May regression invocation accidentally omitted the accepted
species DataFrame. Its exact-query gate stopped before scoring. The
replay harness was corrected to supply the reviewed DataFrame through
the public workflow, after which all 22 native inputs matched. No
production extraction or rankings were changed to obtain parity.
