# TBCatch prototype

Buildless HTML/CSS/JS with a Python standard-library server. The four-panel interface comes from the authorized [TBCatch reference UI](../THIRD_PARTY_NOTICES.md). In normal mode, one confirmed cough recording (3–5 coughs), a measured pulse, and the full 15-field questionnaire are submitted once. The app uses the trusted fold-zero `full_blend_equal` export: BEATs embeddings and a clinical CatBoost blend. No score is a TB probability or a diagnosis.

## Start

From the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1 -UiOnly
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1
powershell -ExecutionPolicy Bypass -File .\prototype\start.ps1 -Phone
```

`-UiOnly` serves visual previews without importing ML libraries. `/api/demo` and `/api/analyze` return 503; example results are explicitly fictional and never sent to inference. Normal mode loads only the private pre-exported bundle, not a trainer. Open http://localhost:8765 on the laptop. For a phone, use the HTTPS LAN address printed by the certificate helper on the same trusted network; accept the local self-signed certificate and grant camera/microphone permissions as needed. The server is not for internet exposure.

If Windows Firewall blocks phone access, run `prototype/allow_phone_access.ps1` manually as Administrator. It permits TCP 8443 from LocalSubnet. Revoke it with `Remove-NetFirewallRule -Name 'NapasMvpHttpsLocal'`.

## Clean clone requirements

1. Python 3.11, a matching torch/torchaudio pair, and `pip install -r prototype/requirements.txt`. Preview mode itself needs only Python's standard library.
2. The authorized BEATs checkpoint at `research/pretrained/v5/BEATs_iter3_plus_AS2M.pt`; `research/assets_v5.json` pins its hash and the vendored encoder source. TabPFN assets are not required for this app.
3. The trusted private export under `research/.local/models/active_full/`: `bundle.joblib`, `bundle.sha256` and `manifest.json`. It is ignored in Git. SHA-256 must match both records and the feature contract before `joblib.load`; never load an untrusted artifact. No V5 fallback or automatic fitting.
4. An authorized local CODA dataset for demo/test fixtures. `python prototype/prepare_demo.py` reads fold metadata from `research/runs/full_audio_clinical_004/nested_splits.json`, cough audio from `data/`, and a separately sourced Welltory PPG file under `research/heart_rate_resources/data/welltory/data/subject_01/PPG.csv` (CC0). Demo pulse and cough are unpaired; all clinical answers are fictional. Missing inputs mean demo unavailable, not fabricated measurements. Generated `demo.json` and WAV files remain ignored.
5. For HTTPS, cryptography in the Python on PATH to create local certificates; never commit generated keys.

## Hosted deployment

Hugging Face menjalankan backend sebagai Gradio Space ZeroGPU; inferensi tetap memakai CPU, sehingga tidak meminta alokasi GPU. Vercel menyajikan `prototype/static` langsung dari GitHub menggunakan `/vercel.json`.

1. Buat Gradio Space publik dengan hardware `ZeroGPU`. Tambahkan variable `TBCATCH_PUBLIC_ORIGIN=https://<project>.vercel.app` dan secret `TBCATCH_PROXY_KEY`.
2. Buat satu kunci dengan `python -c "import secrets; print(secrets.token_urlsafe(32))"` dan gunakan nilai yang sama di Hugging Face serta Vercel.
3. Stage backend: `python prototype/stage_space.py --out prototype/.local/space-deploy`.
4. Jika CLI belum tersedia, jalankan `uv tool install huggingface_hub`. Login dengan `hf auth login`, lalu upload: `hf upload <owner/space> prototype/.local/space-deploy . --type space`.
5. Di Vercel, pilih **Add New → Project**, import repository GitHub ini, pilih Framework Preset `Other`, dan biarkan Root Directory `.`. Tambahkan `HF_SPACE_URL=https://<space>.hf.space` serta `TBCATCH_PROXY_KEY`, lalu deploy.

Jika domain Vercel yang terbit berbeda, ubah `TBCATCH_PUBLIC_ORIGIN` di Space agar sama persis, tanpa garis miring akhir. Model dan checkpoint berada dalam folder staging yang diabaikan Git; jangan commit folder tersebut.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s prototype/tests -q
python prototype/tests/make_camera_fixture.py
$env:BASE_URL = 'http://localhost:8765'; node prototype/tests/design.cjs   # UI-only server
$env:BASE_URL = 'https://localhost:8443'; node prototype/tests/e2e.cjs      # normal -Phone server
$env:BASE_URL = 'https://<your-vercel-domain>'; $env:TBCATCH_E2E_HOSTED = '1'; node prototype/tests/e2e.cjs  # hosted deployment
```

Chrome and Playwright are needed for browser checks. `e2e.cjs` requires an authorized local `prototype/tests/cough_example.wav`, the generated `prototype/test-results/synthetic-72bpm.y4m`, and a ready private model. The Python tests include the same-embedding raw/calibrated parity check when the artifact is present; without it, parity is reported as unavailable. Generated camera footage checks acquisition mechanics only.

## Inputs, interpretation, and limits

The questionnaire asks for age, sex at birth, current cough duration, previous TB and type, blood in cough/weight loss/fever/night sweats in the past 30 days, tobacco/vaping in the past 7 days, and measured height/weight/temperature (or explicit unknown). Previous TB can be pulmonary and extrapulmonary together, or unknown alone. Pulse alone supplies `heart_rate`; unknown measurements become missing values, never zero. The selected `sensitivity90` threshold is saved with the model and may produce false positives. The actual fold-zero model was trained on proper-train records only, not the full cohort; functional parity does not establish clinical accuracy or phone-to-CODA equivalence.

Positive and negative results both advise consultation with a doctor/Puskesmas. WHO [TB screening guidance](https://www.who.int/news-room/questions-and-answers/item/systematic-screening-for-tb) explains follow-up; WHO does not endorse this prototype. Energy-based windows are not a validated cough detector. Camera pulse accuracy and phone recordings have not been validated against the research acquisition path.

The local server does not write audio or questionnaire answers to files; at most four audio embeddings live in server memory. The page does not use localStorage. Same-origin/token/host checks and input-quality bounds remain active. Hosted deployment allows visitors to the configured Vercel domain to use the demo and analysis API without an account; the Hugging Face API still requires the server-side Vercel proxy key and configured Origin.
