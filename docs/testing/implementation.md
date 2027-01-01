# CI modernization implementation

The implementation starts at [upstream `fdbd0ab`](https://github.com/sys-bio/AAAIM/commit/fdbd0ab5d23809bb59b7e0cb4b0e77323a4eec2f).
Upstream main matched the audited baseline. Fork main was
`5d4dfc3513a7175afe3123d386806d60263a7e31` at verification. Work took place
in a dedicated worktree. Pending URI compatibility and manual auto-detection
relocation branches, the archived Cook–Antotate and May–Sershen branches,
and the separate rule-based retirement project were outside this scope.

## Inventory and classification

Guarded baseline collection found 539 test functions in 39 files with tests,
yielding 676 cases. The 40th test-named file, `tests/test_auto_detection.py`,
contains a main-guarded live smoke script and collects zero cases.
Six EC eligibility cases from two functions under
`benchmark/phase3d/ec_eligibility/` were included in baseline discovery and
remain eligible for automatic execution. The test now imports the policy from
its defining module, avoiding the experimental CLI's import-time path changes.

The three approved removals were an end-of-file formatting check, an inline
sort of a literal score mapping, and two inline failure predicates. The
implementation tests for ranking and failure accounting remain. Four tests
cover the new boundaries for DNS, socket connections, loopback, and artifact writes.
The initial implementation had 540 functions and 677 parametrized cases.
Phase 4 added three safeguard functions and four cases, bringing the inventory
to 543 functions and 681 cases.

| Group | Cases | Selection basis |
| --- | ---: | --- |
| A | 605 | Bounded offline tests and tracked references |
| B | 24 | Larger general-purpose audits, retrieval parity, or preinstalled artifacts |
| C | 0 | No retained pytest case calls a real provider |
| D | 52 | Named historical experiments |

The [classification register](classification.csv) has one row per source
function. The before and after columns record how many parametrized cases each
function contributes. For example, frozen reviewer bundle reconstruction
requires gitignored, registry-verified SBML. The reviewer import validator
cases use the committed bundle. The archive-restoration unit test still
extracts its synthetic archive and directs scratch output to its pytest
temporary directory. Tests of validation request and resume mechanics seed a
temporary cache with synthetic provider responses. The assertions about the five
historical cache hits and the exact authorized plan still use those original
cache files in a targeted study run.

## Safeguards and integrity

The pytest plugin in [`aaaim_pytest.py`](../../aaaim_pytest.py) installs the
local guards before test modules are collected. [`pytest.ini`](../../pytest.ini)
sets discovery, strict marker validation, and import mode. The hosted runner
adds a network namespace and makes the scientific source trees read-only for
the test step. Dependency installation runs separately. The workflow keeps
REG-001 and REG-002 in the existing `Sink & Exchange (SSX) Filtering` check.

The initial checkout was clean. The tracked diff under `data/` and
`benchmark/` contains only the EC eligibility test import change. All 15
tracked artifact hashes checked against
[`benchmark/PHASE2_MANIFEST.json`](../../benchmark/PHASE2_MANIFEST.json) matched.
The Phase 2 version file, the selected fusion manifest, and the enriched
UniProt manifest matched the upstream blobs after accounting for Windows
checkout line endings. Historical reference inputs, artifacts and result
files were read only.

## Dependency verification

The shared `aaaim` virtual environment was preserved. Local runs used its
Python 3.12.10 interpreter and pytest 9.2.0. The isolated overlay supplied
OpenAI 1.78.1, Pydantic 2.13.5, and LangChain Core 1.6.2 from
[`requirements-phase3c.txt`](../../benchmark/requirements-phase3c.txt).
This set preserves the exact SDK wire-schema and LangChain parity contracts.
The overlay resolver selected Pydantic Core 2.46.5, HTTPX 0.29.0, and
LangSmith 0.18.5. Final overlay installation took 19.7 seconds locally.
The base environment already reported a Sentence Transformers 5.1.2 /
Transformers 5.17.0 constraint conflict and an Antimony platform warning.
The existing Torch 2.7.1 build ran with CUDA hidden during local tests.

The [workflow](../../.github/workflows/reaction-regression.yml) installs the
[CI dependency set](../../requirements-ci.txt) and Torch 2.7.1 CPU in a GitHub
runner's clean Python 3.12 environment. It does not use the overlay.

## Verification results

| Run | Passed | Failed | Errors | Skipped | Deselected | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Group A, fresh checkout, local pinned overlay | 601 | 0 | 0 | 0 | 76 | 37.96 s |
| Group B, training-population integrity case | 1 | 0 | 0 | 0 | 676 | 11.14 s |

Group A was executed in full, including all REG-001 and REG-002 cases. The
rule-based integration test emitted its existing deprecation warning. Group B
was partially executed. One training-population integrity case ran, and the
hosted Group B selector collected eight cases. Group D was collection-verified
for each of the seven named studies and was not executed. Group C authorization
was tested with synthetic probes, and the repository had zero retained live
pytest cases. The initial selected groups were disjoint and matched all 677
case IDs in the Phase 3 register.

An unmarked injected failure returned pytest status 1, and strict collection
rejected an unknown marker. Synthetic probes verified that collection stays
offline even with external execution authorized. They also verified that a
study selection requires its own external, artifact, and GPU permissions
when the test carries those markers. No live inference ran in verification.

Hosted results and installation timing appear in the
[branch's GitHub Actions runs](https://github.com/janisshin/AAAIM/actions?query=branch%3Aci%2Fexpand-automated-test-coverage).
The fork's default branch lacks the workflow file at the verified revision,
so the hosted Group B dispatch was left for after default-branch integration.
[GitHub manual workflow requirements](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)

## Phase 4 hardening

The write guard now treats every path under a protected artifact root equally.
It suppresses optional bytecode caches during the pytest session. Synthetic
tests verify that cache-shaped paths cannot be written or replaced, that
imports from a protected directory still work, and that Python audit hooks
remain process-local. The hosted regression also checks that a subprocess
inherits an isolated network namespace with only loopback.

The focused safeguard and EC eligibility run passed all 14 cases. The full
local Group A run passed all 605 cases in 37.47 seconds, with zero failures
or skips and 76 deselected cases. Groups B, C, and D were outside the Phase 4
execution scope. The scientific trees had no tracked changes before or after
the run.
