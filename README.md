# TBCatch

Research and a local mobile-web prototype for initial TB screening using cough audio, estimated pulse and reported symptoms. **Investigational research only; not a diagnosis or a validated clinical screening product.**

The app uses the private fold-zero `full_blend_equal` export from `research/runs/full_audio_clinical_004`: BEATs audio embeddings, 15 clinical fields, measured pulse and a clinical CatBoost blend. This exploratory export is not a full-cohort fit or clinical validation; no cross-validation metric describes an individual app result.

The experiment's numerical comparison with the reference paper is descriptive, not evidence of superior performance: it is post-hoc, uses a different cohort, has no cross-study significance test, and the application runs one fold-zero model rather than the ten-fold evaluation. The [experiment report](research/reports/full_audio_clinical_004_report.md) compares ROC-AUC, UAR, sensitivity and specificity and identifies the source artifact for each number.

## Structure

```text
research/           Research code, frozen source/config and tests
prototype/          Python server, inference, copied UI, launcher and browser checks
data/               Local CODA audio, clinical metadata and audit outputs (ignored)
.venv/              Existing local Python 3.11 environment (ignored)
research/.local/    Trusted private export (ignored)
tools/              Repository readiness check
```

Model weights, fitted bundles, participant-level records, datasets, notebook outputs, credentials, certificates, offline wheels and generated test evidence are excluded from Git. A clone contains code and UI assets; it does not contain a ready-trained medical model or permission to redistribute CODA data.

## Run locally

Restore the authorized `research/.local/models/active_full/{bundle.joblib,bundle.sha256,manifest.json}` and the pinned BEATs checkpoint before normal inference. The server checks both SHA-256 records before loading joblib and never falls back to V5. In a clean clone the UI works in preview mode, but inference remains unavailable.

```powershell
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1 -UiOnly
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1
```

Open [http://localhost:8765](http://localhost:8765). To enable the existing local HTTPS phone workflow:

```powershell
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1 -Phone
```

Keep the phone and laptop on the same network and use the HTTPS LAN address printed by the certificate helper. The self-signed certificate warning is expected for this local prototype. See [prototype setup](prototype/README.md) for permissions, firewall scope and clean-clone prerequisites.

## Deploy

Backend hosted menggunakan Hugging Face Gradio Space. Frontend dapat di-import langsung dari repository GitHub ke Vercel; konfigurasi berada di `vercel.json`. Lihat [panduan deployment](prototype/README.md#hosted-deployment).


## Research

Open [the V5 notebook](research/CODA_TB_V5_Research.ipynb) with a compatible Python 3.11 GPU environment. The notebook resolves `research/` and `data/` from the new layout. It defaults to full training; use `MODE="preflight"` for local checks. Do not run full GPU training on this laptop. See [research setup](research/README.md).

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s prototype/tests -q
python prototype/tests/make_camera_fixture.py
node prototype/tests/design.cjs
node prototype/tests/e2e.cjs
python tools/check_repository.py
```

Run `design.cjs` against `server.py --ui-only` (HTTP 8765) and `e2e.cjs` against the normal server (HTTPS 8443 with `-Phone`, or set `BASE_URL` for local HTTP). Browser model checks need Chrome, Playwright and an authorized local cough fixture. Synthetic camera footage only tests device mechanics, not pulse accuracy on people.

## GitHub preparation

The local repository uses `main`. Before a commit, run `python tools/check_repository.py` and review `git diff --cached --stat`. No remote is configured and nothing is pushed automatically. Do not force-add ignored data or credentials. An overall project license has not been selected; third-party licenses are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Limitations

Both results advise consultation with a doctor/Puskesmas. The saved `sensitivity90` threshold prioritizes sensitivity at the cost of false positives; the exported model is fold-zero research, not a validated medical device. Energy-based cough segmentation, phone audio and camera pulse have not been validated against training-data acquisition. A score is not a TB probability. See [prototype setup and limitations](prototype/README.md).
