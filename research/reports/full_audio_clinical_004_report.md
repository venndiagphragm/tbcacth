# Catatan eksperimen full audio-klinis: `full_audio_clinical_004`

**Status:** laporan riset lokal, post-hoc eksploratif. Bukan validasi klinis, model telepon, atau klaim diagnosis.

## Ringkasan

Rerun full audio-klinis menghasilkan mean ROC-AUC mentah endpoint full terpilih sebesar **0,81999 ± 0,04386** pada 10 outer fold, dibanding **0,80422 ± 0,04875** pada run CPU sebelumnya. Selisih mean adalah **+0,01577**. Nilai 0,81999 merupakan rata-rata fold ketika kandidat full dipilih ulang di inner CV, bukan skor satu model ekspor. Kandidat terpilih berbeda antarfold; model yang diekspor di bawah ini hanya kandidat fold 0.

Run dirancang setelah hasil outer test sebelumnya diketahui. Perbandingan dan target ketat `>0,81` karena itu post-hoc eksploratif, bukan konfirmasi independen. SD di sini adalah simpangan baku antarfold, bukan confidence interval.

## Kronologi metode dan hasil

| Tahap | Yang dapat dipastikan dari arsip lokal | Batas bukti |
|---|---|---|
| V5 | Metode mencakup BEATs beku, TabPFN v2, fitur klinis lengkap, kandidat audio dan mobile, nested evaluation, serta XAI. Lihat `research/V5_README.md`. | Arsip transfer hasil `experiment_v5_001_RETURN.zip` tidak tersedia di workspace ini. Catatan V5 menyatakan belum ada skor V5 yang tersedia. Tidak dicantumkan angka hasil historis V5. |
| Perbaikan XAI V5 | `research/V5_XAI_FIX_README.md` menjelaskan perbaikan diagnostik dan fallback inferensi pointwise untuk XAI. Bobot, hyperparameter, cutoff, prediksi test, dan skor lama dipertahankan. | Perbaikan ini bukan perubahan atau peningkatan model. |
| CPU baseline `cpu_model_available_data_001` | 1.040 peserta, 9.281 audio solicited, 10 outer × 5 inner fold, pemilihan inner ROC-AUC lalu PR-AUC lalu ID. Mean raw ROC-AUC selected full `0.8042224742891712`, SD `0.04874580186861074`. Fold 0 memilih `full_beats_cb_trial_1`. | Hasil eksploratif pada subset lokal, bukan reproduksi paper. |
| Full audio-klinis `full_audio_clinical_004` | Kandidat tetap dan equal blend ditambahkan; run memakai cohort dan split referensi yang sama. Fold 0 memilih `full_blend_equal`; 8/10 fold memilih blend, 1/10 `full_paper_cb`, 1/10 baseline `full_beats_cb_baseline`. | Desain rerun melihat hasil outer-test terdahulu. Kandidat pemenang fold-wise tidak tetap. |
| Ekspor lokal | Bundle blend fold 0 diekspor setelah pemeriksaan checksum, signature, cakupan OOF, metadata, dan paritas prediksi raw serta calibrated. SHA-256: `868ad695164dda3648472976d5226211caade3ae1cfaeafdf573a32ea07be9cf`. | Bundle dilatih hanya pada proper-train fold 0. Bukan model yang dilatih ulang pada seluruh 1.040 peserta. |

## Cohort dan batas audit

Run memuat **1.040 peserta dan 9.281 WAV solicited**; unit split dan evaluasi adalah peserta, bukan rekaman. Split 10×5 memakai seed 42; 15% data training outer disisihkan untuk kalibrasi. PCA dan preprocessing audio dipasang pada data training yang sesuai. OOF proper-train melatih isotonic calibrator, sementara cutoff dihitung dari peserta calibration saja. Pemilihan kandidat memakai mean inner ROC-AUC, kemudian PR-AUC, kemudian ID. Outer-test label tidak dipakai untuk memilih kandidat dalam proses fold, namun rancangan keseluruhan tetap post-hoc karena eksperimen terdahulu memengaruhi kandidat.

Audit lokal (`data/dataset-audit/local-full/HASIL_AUDIT.md`) menunjukkan metadata solicited merujuk 9.772 nama audio dan 491 tidak tersedia pada mirror; 1.082 peserta ada pada metadata solicited, 1.040 di antaranya memiliki audio lokal. Manifest eksperimen mencakup 9.281 WAV yang diaudit; checksum audit run menyatakan semuanya terverifikasi. Manifest training membawa review flags, bukan keputusan final untuk menghapus data. Audit teknis menghitung 189 WAV solicited dengan lebih dari 1% sampel pada batas PCM. Nilai ini adalah flag clipping, bukan penilaian klinis atau keputusan eksklusi otomatis.

Audit menemukan 23 peserta klinis tidak dirujuk metadata solicited dan satu peserta dengan referensi mikrobiologi kosong. Label tidak dikoreksi untuk menyamakan distribusi dengan tabel publikasi. Indonesia tidak ada di cohort solicited ini. Dataset berasal dari mirror parsial; kesamaan checksum hanya mengikat salinan terhadap mirror yang diaudit, bukan membuktikan izin rilis resmi. Lisensi distribusi dataset belum terselesaikan. Data mentah, audio, baris peserta, fitur peserta, dan bobot tidak disertakan dalam laporan ini.

## Perbandingan hasil utama

AUC pada tabel pertama adalah **raw ROC-AUC**, dihitung sebelum isotonic calibration. Perbandingan raw AUC hanya dilakukan terhadap raw AUC.

| Hasil full | Raw ROC-AUC mean ± SD | Interpretasi |
|---|---:|---|
| CPU baseline selected full | 0,80422 ± 0,04875 | Kandidat dipilih ulang per fold pada run sebelumnya. Sumber: `research/runs/cpu_model_available_data_001/run_summary.json`, `roc_auc_targets.full`. |
| Rerun selected full | 0,81999 ± 0,04386 | Kandidat dipilih ulang per fold pada rerun; melampaui target deskriptif `>0,81`. Sumber: `research/runs/full_audio_clinical_004/run_summary.json`, `selected_full_raw_roc_auc_mean` dan `selected_full_raw_roc_auc_sd`. |
| Fixed BEATs full baseline | 0,80759 | Kandidat baseline tetap, mean fold raw AUC. |
| Fixed clinical-only | 0,81776 | Kandidat klinis tetap, tanpa BEATs. |
| Fixed equal blend | 0,82131 ± 0,04255 | Blend tetap, bukan endpoint selected fold-wise. |

Rerun selected minus CPU baseline selected adalah `+0,0157676950998185` raw-AUC mean. Fixed blend minus fixed clinical-only adalah `+0,0035427145449832276`. Fixed BEATs full minus fixed clinical-only adalah `−0,01016949701840808`. Perbedaan ini bersifat deskriptif dan tidak menunjukkan efek kausal audio. Sumber angka fixed-candidate: `research/runs/full_audio_clinical_004/mean_std_metrics.csv`, kolom `raw_roc_auc`; `run_summary.json` untuk baseline full dan clinical-only.

### Batas perbandingan dengan paper acuan

Paper acuan adalah Kafentzis dan Selisios, [“Tuberculosis Screening from Cough Audio: Baseline Models, Clinical Variables, and Uncertainty Quantification”](https://doi.org/10.3390/s26041223), Tabel 7. Perbandingan berikut memakai hasil tingkat peserta (*cougher*) dan policy Youden karena UAR, sensitivity, dan specificity bergantung pada cutoff. AUC proyek dicantumkan dalam bentuk raw dan calibrated agar definisinya tidak tersamarkan.

| Hasil | Kohort | ROC-AUC | UAR | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Paper, fused LR | 1.105 peserta / 9.772 audio | 0,80 ± 0,05 | 0,71 ± 0,05 | 0,70 ± 0,12 | 0,73 ± 0,12 |
| Paper, fused CatBoost | 1.105 peserta / 9.772 audio | 0,81 ± 0,05 | 0,73 ± 0,05 | 0,78 ± 0,12 | 0,67 ± 0,14 |
| Run ini, fixed `full_blend_equal` | 1.040 peserta / 9.281 audio | raw 0,82131 ± 0,04255; calibrated 0,81685 ± 0,04300 | 0,72415 ± 0,05321 | 0,75333 ± 0,15073 | 0,69496 ± 0,12911 |

Paper tidak melaporkan satu konfigurasi dengan sensitivity 0,78 sekaligus specificity 0,73. Sensitivity 0,78 dan specificity 0,67 berasal dari fused CatBoost; specificity 0,73 dan sensitivity 0,70 berasal dari fused LR. Paper juga mencantumkan heart rate sebagai input klinis fused, sehingga denyut bukan pembeda input antara hasil fused tersebut dan run ini. Pembeda yang tetap ada adalah cohort/subset, representasi audio, keluarga model, kebijakan audit audio, dan detail protokol.

Selisih AUC 0,82131 terhadap 0,81 hanya perbandingan deskriptif. Besarnya kecil dibanding SD antarfold masing-masing, tetapi fakta itu sendiri bukan uji signifikansi. Tidak ada uji statistik lintas studi di artefak run, dan cohort serta split tidak berpasangan. Karena itu dokumentasi ini tidak mengklaim model lebih unggul, setara, atau berbeda signifikan dari paper acuan. Klaim yang didukung hanya bahwa mean AUC eksploratif lokal sedikit lebih tinggi secara numerik.

`run_summary.json` memuat ringkasan endpoint selected dan label post-hoc. `mean_std_metrics.csv` memuat mean serta SD kandidat tetap, bukan nilai per fold. Audit per fold memerlukan `outer_fold_metrics.csv`; ketiga file harus dibaca bersama agar perbandingan tidak mencampur endpoint selected, kandidat tetap, dan model fold 0 aplikasi.

### Metrik endpoint selected full, rerun

Baris di bawah memfilter `outer_fold_metrics.csv` pada `endpoint=full` dan `selected=True`, lalu menghitung mean serta SD sample antarfold. Raw ROC-AUC dan calibrated ROC-AUC mengukur skor continuous; threshold policy tidak mengubah keduanya. PR-AUC dan Brier memakai probabilitas calibrated pada test fold. UAR, sensitivity, dan specificity memakai cutoff policy fold tersebut.

| Policy | Raw ROC-AUC | Calibrated ROC-AUC | PR-AUC | UAR | Sensitivity | Specificity | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Youden | 0,81999 ± 0,04386 | 0,81626 ± 0,04392 | 0,63140 ± 0,07089 | 0,72584 ± 0,05240 | 0,74618 ± 0,14882 | 0,70549 ± 0,12613 | 0,14653 ± 0,01717 |
| Sensitivity90 | 0,81999 ± 0,04386 | 0,81626 ± 0,04392 | 0,63140 ± 0,07089 | 0,68347 ± 0,07195 | 0,91884 ± 0,04390 | 0,44811 ± 0,14679 | 0,14653 ± 0,01717 |

Youden memilih cutoff pada peserta calibration yang memaksimalkan `sensitivity − false-positive-rate`; tie dipecahkan dengan false-positive-rate lebih rendah lalu cutoff lebih tinggi. `sensitivity90` memilih cutoff calibration dengan sensitivity sekurangnya 0,90 dan false-positive-rate terendah, lalu cutoff lebih tinggi. UAR adalah rata-rata sensitivity dan specificity. PR-AUC adalah area precision-recall; Brier adalah mean squared error probabilitas terhadap label biner. Nilai ± menunjukkan SD antar-outer-fold, bukan ketidakpastian model atau confidence interval.

Sumber: `research/runs/full_audio_clinical_004/outer_fold_metrics.csv`, kolom `selected`, `endpoint`, `policy`, `raw_roc_auc`, `roc_auc`, `pr_auc`, `uar`, `sensitivity`, `specificity`, `brier`. Nilai diringkas ulang dengan filter yang disebutkan, bukan diambil dari satu baris test.

### Lima kandidat full, per policy

Mean ± SD atas outer fold untuk setiap kandidat tetap, dari `mean_std_metrics.csv`. Raw ROC-AUC tidak bergantung pada policy; metrik calibrated/PR-AUC dihitung atas probabilitas calibrated. UAR mengikuti cutoff policy pada peserta calibration.

**Youden**

| Kandidat | Raw ROC-AUC | Calibrated ROC-AUC | PR-AUC | UAR |
|---|---:|---:|---:|---:|
| `full_beats_cb_baseline` | 0,80759 ± 0,04596 | 0,80064 ± 0,04529 | 0,61249 ± 0,07678 | 0,73219 ± 0,05596 |
| `v5_beats_full_cb_01` | 0,80348 ± 0,04372 | 0,79898 ± 0,04194 | 0,60220 ± 0,06933 | 0,72865 ± 0,06222 |
| `full_paper_cb` | 0,80060 ± 0,04985 | 0,80214 ± 0,04644 | 0,59898 ± 0,06412 | 0,71615 ± 0,04641 |
| `full_blend_equal` | 0,82131 ± 0,04255 | 0,81685 ± 0,04300 | 0,62938 ± 0,07361 | 0,72415 ± 0,05321 |
| `clinical_full_beats_cb_baseline` | 0,81776 ± 0,04669 | 0,81618 ± 0,04591 | 0,61422 ± 0,08756 | 0,72740 ± 0,05992 |

**Sensitivity90**

| Kandidat | Raw ROC-AUC | Calibrated ROC-AUC | PR-AUC | UAR |
|---|---:|---:|---:|---:|
| `full_beats_cb_baseline` | 0,80759 ± 0,04596 | 0,80064 ± 0,04529 | 0,61249 ± 0,07678 | 0,66580 ± 0,05082 |
| `v5_beats_full_cb_01` | 0,80348 ± 0,04372 | 0,79898 ± 0,04194 | 0,60220 ± 0,06933 | 0,65063 ± 0,05922 |
| `full_paper_cb` | 0,80060 ± 0,04985 | 0,80214 ± 0,04644 | 0,59898 ± 0,06412 | 0,67348 ± 0,04154 |
| `full_blend_equal` | 0,82131 ± 0,04255 | 0,81685 ± 0,04300 | 0,62938 ± 0,07361 | 0,69428 ± 0,07359 |
| `clinical_full_beats_cb_baseline` | 0,81776 ± 0,04669 | 0,81618 ± 0,04591 | 0,61422 ± 0,08756 | 0,68606 ± 0,07517 |

Sumber kedua tabel kandidat: `research/runs/full_audio_clinical_004/mean_std_metrics.csv`, baris kandidat, endpoint, policy dan kolom `raw_roc_auc`, `roc_auc`, `pr_auc`, `uar` (`mean`, `std`). Kandidat clinical-only memiliki endpoint `clinical_full`; ia disertakan sebagai kontrol full-input, bukan diperlakukan sebagai endpoint full terpilih.

### Inferensi

Latensi p50/p95 dalam detik dari `inference_latency_summary.csv`, kolom `p50_seconds` dan `p95_seconds`:

| Kandidat | p50 (detik) | p95 (detik) |
|---|---:|---:|
| `clinical_full_beats_cb_baseline` | 0,00484 | 0,01141 |
| `full_beats_cb_baseline` | 0,11020 | 0,16955 |
| `v5_beats_full_cb_01` | 0,11010 | 0,16984 |
| `full_paper_cb` | 0,02561 | 0,03976 |
| `full_blend_equal` | 0,11191 | 0,17102 |

Pengukuran mencakup tahap `audio_to_classifier_seconds` pada rekaman solicited contoh per fold; tidak termasuk keseluruhan pengalaman telepon, pengambilan audio, jaringan, atau latensi perangkat target. Jangan menganggap angka ini sebagai performa aplikasi.

## Model aktif lokal dan batas pakai

Bundle hasil verifikasi berada di `research/.local/models/active_full/` bersama `bundle.sha256` dan `manifest.json`. Ekspor menyalin byte bundle fold 0 tanpa retraining dan membandingkan prediksi raw serta calibrated source-versus-export pada satu peserta calibration dengan toleransi absolut `1e-12`. SHA-256 sumber dan ekspor sama: `868ad695164dda3648472976d5226211caade3ae1cfaeafdf573a32ea07be9cf`. Manifest tidak berisi participant ID.

Input full memuat BEATs bersama 16 field klinis/HR: `age`, `sex`, `height`, `weight`, `reported_cough_dur`, `tb_prior`, `tb_prior_Pul`, `tb_prior_Extrapul`, `tb_prior_Unknown`, `hemoptysis`, `temperature`, `weight_loss`, `smoke_lweek`, `fever`, `night_sweats`, `heart_rate`. Prototipe sekarang mengumpulkan kontrak input penuh tersebut dan memakai bundle fold 0. Kesesuaian kontrak tidak memvalidasi rekaman audio telepon, estimasi denyut kamera, atau akurasi klinis aplikasi.

Bundle fold 0 dilatih pada proper-train fold 0, dengan isotonic calibration OOF dan cutoff dari fold calibration. Pada outer test fold 0 (`n=104`), kandidat yang diekspor menghasilkan raw ROC-AUC 0,79887, calibrated ROC-AUC 0,79112, UAR 0,61748, sensitivity 0,89286, dan specificity 0,34211 pada policy `sensitivity90`. Ini satu hasil held-out untuk model yang sama dengan aplikasi, bukan estimasi performa deployment. Mean raw ROC-AUC 0,81999 berasal dari sepuluh model fold-wise dengan seleksi ulang, sedangkan mean fixed-blend 0,82131 berasal dari sepuluh model `full_blend_equal` yang berbeda. Keduanya tidak boleh dilekatkan pada bundle aplikasi fold 0.

## Batas interpretasi

Run bersifat post-hoc exploratory; outer-test hasil terdahulu memengaruhi desain kandidat. SD antarfold bukan confidence interval dan tidak memperhitungkan adaptasi eksperimen, ketidakpastian sumber data, atau validasi eksternal. Ini bukan validasi klinis, bukan validasi rekaman telepon, dan bukan sistem diagnosis. Non-TB tidak berarti sehat. Tidak ada dasar di sini untuk klaim kausal bahwa audio meningkatkan kinerja di atas klinis saja.

Sumber tabel/angka: `research/runs/full_audio_clinical_004/run_summary.json`, `outer_fold_metrics.csv`, `mean_std_metrics.csv`, `inference_latency_summary.csv`, `outer_00/selection.json`, `resolved_config.json`, `candidate_grid.json`, `nested_splits.json`, dan `data_provenance.json`; audit cohort: `data/dataset-audit/local-full/HASIL_AUDIT.md`. Semua hasil peserta-individual dan artefak model tetap lokal serta di-ignore oleh Git.
