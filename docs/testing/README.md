# Testing AAAIM

Test purpose describes the behavior or evidence a test protects. A test can cover
core functionality, integration, regression protection, scientific data integrity,
scientific methodology and reproducibility, execution reliability and safety, or
study-specific reproducibility. Execution group controls when it runs.

| Group | Use | Selection |
| --- | --- | --- |
| A | Fast, deterministic CPU tests with synthetic fixtures or tracked references | `python -m pytest` |
| B | General-purpose tests that need more CPU time, a GPU, or locally installed resources | `python -m pytest --suite=extended -m "not local_artifacts and not gpu"` for the hosted subset |
| C | Live external integration requiring explicit authorization | `python -m pytest --suite=external --allow-external-api` |
| D | Verification of a named historical study, run only when needed | `python -m pytest --suite=study --study=reaction-error-audit` |

Use the repository's `aaaim` interpreter. On Windows, replace `python` in
these commands with `& .\aaaim\Scripts\python.exe`. For a new CI environment,
install CPU PyTorch and then `requirements-ci.txt` before running the tests.
The workflow specifies the Python and PyTorch versions. Installation has a
separate timing in the job summary.

## Adding tests

- Put ordinary `test_*.py` or `*_test.py` files in `tests/`, or next to covered
  code under `benchmark/`. Leave ordinary tests unmarked. Use temporary paths
  for output and stub provider calls or use a mock transport.
- Use `@pytest.mark.slow` for substantial runtime. Add
  `@pytest.mark.local_artifacts` for files missing from a standard checkout and
  `@pytest.mark.gpu` for required GPU hardware. A local run with preinstalled
  resources can use `--suite=extended --allow-local-artifacts` and add
  `--allow-gpu` when applicable. Narrow the run to the relevant node or marker.
  The public encoder checks use `AAAIM_TEST_ENCODER_DIR`. Full-catalog CPU
  inference also needs `AAAIM_TEST_FULL_CATALOG=1` and the resources described
  in [grounded retrieval verification](../rrf_grounded_verification.md).
  Reviewer bundle reconstruction requires the checksum-verified SBML files at
  the local paths listed in [the model registry](../../benchmark/manifest/model_registry.json).
- Mark tests that can call real external services with
  `@pytest.mark.external_api` and keep provider initialization in the test or its
  fixtures. Select Group C and supply `--allow-external-api` only after obtaining
  authorization for the provider, resources and budget. There are currently zero
  retained live pytest cases. This option does not change provider-side gates.
- Use `@pytest.mark.study_specific("study-id")` for a claim about a particular
  historical experiment, protocol or result. Keep reusable safety, leakage,
  evaluation and shared data checks in A or B as appropriate, even if the
  tests were introduced during a study. Studies are intentionally run rarely.

Add `--collect-only` to preview the selected suite or study. Use `-k`, `-m`
or a node ID to narrow a selection. Study membership takes precedence over the
other markers. A selected study case with a resource or service marker still
requires its corresponding `--allow-…` flag. The
[classification register](classification.csv) records the initial inventory, old
skip conditions and study IDs. The [implementation report](implementation.md)
records verification and the scope of the migration.

## CI and scientific files

The `Sink & Exchange (SSX) Filtering` check runs Group A on pushes and pull
requests, including REG-001 and REG-002. Its manual workflow dispatch runs the
hosted subset of Group B once the workflow exists on the default branch.
[GitHub manual workflow requirements](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)

The check reports selection, outcomes, and durations.
A deselected test belongs to another group or was removed by the requested
filter. A skip means a selected case did not run and should have a reason in
`-ra` output. An unknown marker or a failing ordinary test fails the job.

On local runs, the Python audit hook protects audited operations in the
pytest process during collection and offline execution. It does not sandbox
child processes or native networking. The hosted workflow puts pytest and its
child processes in a separate network namespace with loopback as its only
interface, covering native sockets too.

The hosted job makes `benchmark/` and `data/` read-only during tests and
checks tracked files afterward. The local audit hook rejects audited Python
writes to those trees and explicitly configured local artifact roots, including
paths under `__pycache__`. Pytest and Python imports run without writing bytecode
caches during the session. Write regression outputs to `tmp_path` and use
copies when a test needs to corrupt an artifact. Keep existing checksum and
experiment authorization checks in place.
