# Repository Update Plan

## Python 3.14 / pyannote 4 Migration Status

- **Implementation status:** integrated on `main` after separate configuration, source, test, and review lanes.
- **Runtime:** CPython 3.14.3 managed by `uv` inside the Nix flake; no Nix-provided Python package is used.
- **Diarization:** pyannote-audio 4.1.1 loads `pyannote/speaker-diarization-3.1` through `Pipeline.from_pretrained` and processes the full recording in memory.
- **Validation:** Nix shell sync, `uv lock --check`, `uv pip check`, Python compilation, 16 pytest tests, and 85% source coverage pass.
- **Credentialed smoke test:** pipeline load and a silent 2-second CPU inference completed successfully on Python 3.14.3.
- **Remaining action:** live CUDA/MPS/microphone smoke tests and owner decisions on branch cleanup and model-revision pinning.

## Baseline

- **Original state:** `main` matched `origin/main` at `d617821`.
- **Open GitHub issues:** none.
- **Open or draft pull requests:** all PRs 1-12 were merged.
- **Stale work:** remote feature branches from merged PRs remain candidates for deletion.
- **Initial validation:** `uv lock --check`, `uv pip check`, Python compilation, and 5 pytest tests passed.
- **Initial coverage:** 53% for `src/main.py`.

## Goals

1. Make project identity and user-facing documentation consistent with the actual speech-to-text/diarization behavior.
2. Make runtime configuration explicit and remove avoidable startup and empty-recording failures.
3. Raise automated coverage around configuration, recording, and resampling.
4. Add CI for supported platforms.
5. Bring GitHub metadata and stale branch references up to date without merging or publishing dependency upgrades blindly.
6. Stage dependency upgrades only after compatibility evidence is collected.

## GitHub and Repository Audit

| Item | Finding | Current state |
|---|---|---|
| Issues | No issues exist; Issues are enabled | No issue action is needed |
| PR #11 | Merged as commit `d617821` | Description was updated to document explicit `HF_TOKEN` handling and final migrated behavior |
| PR #12 | Merged and accurate | No update needed |
| Open PRs | None | No merge action needed |
| Remote feature branches | Merged branches remain as remote refs | Deletion is still owner-approved policy work; no branches have been deleted |
| Branch deletion setting | GitHub currently retains deleted PR head branches | Owner decision is required to enable automatic deletion |
| CI | No workflow existed in the original baseline | `.github/workflows/tests.yml` now runs Python 3.14 tests and coverage |
| Releases | No releases exist | No release action requested |

## Workstreams

### C1: Configuration and Python 3.14 — complete

**Files:** `.python-version`, `pyproject.toml`, `uv.lock`, `flake.nix`, `Justfile`, `README.md`

- CPython 3.14 is selected by `.python-version` and `pyproject.toml`.
- uv installs and manages the interpreter inside the Nix development shell.
- The Nix shell provides `uv`, `just`, and PortAudio rather than a Nix-managed Python package.
- Native dependencies use prebuilt wheels and `[tool.uv] no-build = true` prevents local compilation.
- NumPy, pyannote-audio, Transformers, Hugging Face Hub, Torch, TorchCodec, SoundDevice, pytest, and pytest-cov are direct runtime or development dependencies.

**Acceptance:** `nix develop`, `uv sync --python 3.14 --all-groups`, `uv lock --check`, and `uv pip check` pass.

### C2: Runtime and pyannote 4 migration — complete

**Files:** `src/main.py`

- `Diarizer.load()` calls `Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)` and moves the pipeline to CUDA/MPS/CPU.
- `Diarizer.diarize()` sends the complete waveform and 16 kHz sample rate to pyannote in memory.
- `DiarizeOutput.speaker_diarization` is converted into `DiarizationSegment` values; direct annotations remain supported.
- Whisper receives the configured `TRANSCRIPTION_LANGUAGE`, defaulting to `portuguese` for missing or whitespace-only values.
- Empty recordings return no transcription work, and recording `RuntimeError` values return the REPL to the prompt.

**Acceptance:** source imports and compile under Python 3.14; real CPU model loading and silent-audio inference pass.

### C3: Tests and CI — complete

**Files:** `tests/conftest.py`, `tests/test_main.py`, `.github/workflows/tests.yml`

- SoundDevice is mocked so unit tests need no live microphone.
- Tests cover no-capture, resampling, empty audio, clipped segments, language fallback, model device priority, pipeline loading/input shape, missing tokens, and REPL recovery.
- CI uses Python 3.14 and runs dependency sync, dependency checks, pytest, and coverage.
- No unit test requires a Hugging Face secret.

**Acceptance:** 16 tests pass with 85% coverage under CPython 3.14.3.

### C4: Dependency upgrade audit — complete

**Files:** `pyproject.toml`, `uv.lock`

- The coordinated Python 3.14 stack was tested as a resolved wheel-only environment.
- The full-recording implementation is based on the in-memory pyannote-audio 4 pipeline.
- Future package upgrades should be staged by compatibility instead of updating every outdated package at once.
- Live CUDA/MPS behavior and microphone capture remain hardware-dependent smoke-test gates.

### R1: Repository publication — remaining

- Push the local migration commits to `origin/main` only after final review and owner authorization.
- Run `nix flake check --no-build` as a final Nix gate.
- Run unit/coverage and real CPU model smoke gates.
- Decide whether live CUDA/MPS/microphone smoke tests should run in a separate credentialed workflow.

### R2: Branch and GitHub policy — owner decision

- Confirm whether merged remote branches may be deleted.
- Confirm whether GitHub automatic branch deletion should be enabled for future merges.
- Do not delete branches or alter repository settings until the owner approves.

## Lane Board

| Lane | Status | Handoff or remaining gate |
|---|---|---|
| C1 Python 3.14 configuration | Complete | `uv.lock`, Nix shell, and `.python-version` are integrated |
| C2 pyannote 4 runtime | Complete | Live hardware/microphone smoke tests remain |
| C3 tests and CI | Complete | CI has a Linux unit-test gate |
| C4 dependency audit | Complete | Future upgrades require a coordinated compatibility review |
| R1 repository publication | Waiting for owner authorization | Push/PR decision and final review |
| R2 branch and GitHub policy | Waiting for owner approval | Remote branch deletion and automatic-branch-deletion setting |

## Execution Order

1. **Validated:** migrate configuration, runtime, tests, CI, and codebase documentation.
2. **Review:** run source, tests/CI, and documentation reviewers over the integrated result.
3. **Complete remaining hardware gate:** run live CUDA/MPS/microphone smoke tests where available.
4. **Publish:** push or open a PR only after owner authorization.
5. **Clean up:** delete merged remote branches and enable automatic deletion only after policy approval.

## Verification Gates

- `git diff --check`
- `nix flake check --no-build`
- `nix develop --command uv python install 3.14`
- `uv lock --check`
- `uv pip check`
- `uv run --python 3.14 python -m compileall -q src tests`
- `uv run --python 3.14 pytest`
- `uv run --python 3.14 pytest --cov=src --cov-report=term-missing`
- Fresh review of source, tests, docs, and external metadata.
- Real microphone/model smoke test remains a credentialed, hardware-dependent gate; unit-test success does not replace it.

## Explicitly Deferred or Out of Scope

- Repository rename from `experiment--speech-to-text` to a new GitHub slug.
- Merge of a dependency upgrade PR without compatibility evidence.
- Windows support despite the [pyproject.toml](../../pyproject.toml) platform exclusion.
- Persistent storage or a database.
- Realtime streaming transcription/UI changes.
- Batch ASR optimization or a new diarization backend.
- Deletion or creation of GitHub branches/issues/PRs without final owner confirmation, except approved PR description updates.
