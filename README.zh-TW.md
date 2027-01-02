# Meeting ASR Benchmark

[English](./README.md) | [繁體中文](./README.zh-TW.md)

本專案是一套可重現的多語者語音辨識（ASR）與語者分離（Speaker Diarization）評測架構，同時支援 **Apple Silicon（MLX + CoreML）** 與 **NVIDIA CUDA / vLLM**，包含中文 CJK UTF-8 對齊修補、`CER` / `cpCER` / 時間區間交集 `DER` 計分器、實驗性重疊觸發雙速混合分流、適用於 MLX 與 CUDA Cohere 後端的選用重複生成防護、針對長音檔的 CUDA chunk micro-batching（每批 16 chunks），以及公開 `AISHELL-4` 測試集管線。

---

## 架構總覽

```mermaid
flowchart TD
    A["16 kHz 單聲道 PCM WAV 輸入"] --> B["Fast Path ASR\n(Cohere Transcribe 2 MLX / CUDA Transformers / vLLM HTTP)"]
    A --> C["Fast Path 語者分離\n(Senko CoreML/CUDA/CPU 或 pyannote)"]
    B --> D["對齊引擎 (src/alignment/aligner.py)\n詞級投票 + 停頓吸附 + 微孤島平滑"]
    C --> D
    D --> E{"實驗性 Hybrid 分流 (M4)\n重疊偵測 (pyannote)"}
    E -- "低重疊 / 未觸發" --> F["Fast Path 多語者逐字稿"]
    E -- "預算內且通過防呆" --> G["VibeVoice-ASR 4-bit MLX -> CAM++ 映射"]
    G --> H["Hybrid 逐字稿 + 採用率統計"]
    F --> I["scripts/score.py"]
    H --> I
    A --> M["MOSS MLX"] --> I
    A --> Q["Qwen3-ASR MLX · CER only"] --> I
```
Cohere 重複防護需手動啟用。執行環境由 benchmark 記錄，評分讀取預測檔。

---

## 功能與驗證狀態

> **實測範圍**　Apple M4 已完成 AISHELL-4 五個切片、共 15 組實測；**NVIDIA L4（Colab）** 已完成全部 5 個 AISHELL-4 切片實測（含無防護基準、`--cohere-guard` 與 `micro-batch 16` 至 60 分鐘）。`vLLM` 併發壓測與 RTX 3090 / RTX 5090 仍待實機驗證。

| 後端名稱 | 組成元件 | 實作與測試狀態 | 硬體實測狀態 |
|---|---|---|---|
| `moss-0.9b-mlx-8bit` | MOSS 0.9B | [原生多人稿](docs/experiments.md#native-mlx) | M4 實跑 45 秒，重播共 5 片（含同一 45 秒片段） |
| `qwen3-asr-1.7b-mlx` | Qwen3-ASR 1.7B | [純文字 CER](docs/experiments.md#native-mlx) | M4 實跑 45 秒，重播共 5 片（含同一 45 秒片段） |
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | 已實作並通過離線測試 *（MLX 上限 59 分鐘）* | M4 實測 2 個切片 |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | 已實作並通過離線測試 | M4 實測 4 個切片 |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | 已實作並通過離線測試 | M4 實測 5 個切片 |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | 已實作並通過離線測試 *（需 HF 授權）* | M4 實測 2 個切片 |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote + VibeVoice + CAM++ | **實驗性功能** *（含幻覺防護與採用率指標）* | M4 實測 2 個切片 |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` + Senko | 已實作並通過單元測試 *（Guard + Micro-batch 16 + SHA 解析）* | **NVIDIA L4 實測 5 個切片** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` + Senko | 已實作並通過單元測試 *（Guard + Micro-batch 16 + SHA 解析）* | **NVIDIA L4 實測 5 個切片** |
| `cohere-2b-vllm-senko` | vLLM OpenAI HTTP + Senko | 用戶端、啟動腳本與併發壓測已通過 Mock 測試 | **待 GPU / vLLM 伺服器實測** |

---

## 專案結構

```text
ASR/
├── .env.example                    # HF 快取路徑設定範本（嚴禁提交真實 .env）
├── .dockerignore                   # 預設全拒 (*) 並僅放行經審核的公開檔案與 .bundle_version.json
├── pyproject.toml                  # Python 3.12 相依（Darwin 條件標記 + 選用 [cuda] extra）
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # 第三方授權與來源
├── README.md / README.zh-TW.md
├── docs/                           # architecture.md, benchmarks.md, experiments.md, roadmap.md
├── configs/
│   ├── m4_default.yaml             # Apple M4 預設推論設定（支援 CLI 覆寫）
│   └── cuda_default.yaml           # NVIDIA CUDA / vLLM 預設設定（CUDA 後端已於 Colab L4 實測）
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 組公開 AISHELL-4 測試切片與 SHA-256 checksum
├── deploy/cuda/                    # Dockerfile, check_env.py (--require-cuda), Colab L4 Notebook, GPUTW 與 vLLM 腳本
├── src/
│   ├── app/                        # 音訊匯入、顯示、校對與匯出
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, cohere_guard.py, vibevoice_mlx.py, cohere_vllm.py, native_mlx.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, attribution.py, baseline_audit.py, fusion.py, aishell4.py, provenance.py
├── scripts/
│   ├── transcribe_meeting.py       # 本機會議逐字稿 CLI
│   ├── benchmark.py                # 統一跨平台 CLI（支援 --config YAML 覆寫）
│   ├── attribute_errors.py          # 依時間區間歸因編輯錯誤的診斷工具（僅輸出統計數字）
│   ├── audit_m4_baseline.py        # 離線重評既有預測、比較 Guard 與診斷講者歸屬
│   ├── gpu_benchmark.py            # CUDA / vLLM 常駐暖機、ASR-only / E2E 併發壓測與版本追溯
│   ├── export_deploy_bundle.py     # Tracked 交集乾淨部署包產生器（去除 UID/GID 與符號連結）
│   ├── prepare_aishell4.py         # 可重現下載與切分 AISHELL-4 公開切片
│   ├── build_gt_reviewer.py        # 單檔本機 HTML 音檔試聽／校對與 GT JSON 工具
│   └── score.py                    # 批次計算 CER / cpCER / 區間交集 DER CLI
└── tests/                          # 共 305 項離線單元與 Mock 測試（橫跨 13 個測試模組）
```

---

## 快速開始

### 1. 硬體與軟體前提
- **工具鏈**：Python `>=3.12,<3.13` 與 `uv`。
- **Apple Silicon M4**：macOS `arm64`（`uv sync`）。
- **Linux / NVIDIA CUDA**：`uv sync --extra cuda --no-dev`，另安裝 `transformers` main 分支與 `senko`（見 [`deploy/cuda/README.md`](./deploy/cuda/README.md)）；實機執行需 NVIDIA CUDA 驅動與模型下載網路。
- **音訊與快取**：基準測試輸入須為 `16 kHz` 單聲道 `16-bit PCM WAV`。預設啟用離線快取（`HF_HUB_OFFLINE=1`），首次下載請加 `--allow-online`；若使用受限模型 `pyannote/speaker-diarization-community-1` 需先登入 `hf auth login`。可複製 `.env.example` 為 `.env` 自訂 `HF_HOME`。
- 隨附的 M4 與 CUDA 設定預設離線。自訂 YAML 可覆寫預設，CLI 旗標優先。Colab 範例明確使用 `--allow-online`。

### 2. 執行全數離線單元測試（不需私有資料、GPU 或模型下載）

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

預期結果：**305 項單元測試**全數通過（`OK`）。無 ffmpeg 時會跳過兩項解碼測試。Linux 端匯入管線模組時不會匯入 `mlx`。

已有 M4 預測 JSON 時，可用 [離線基準查核](docs/experiments.md#offline-m4-baseline-audit) 重評、比較重複防護開關前後的結果，並檢查總發言時間較短的講者是否被正確辨識。全程使用 CPU，無需載入模型。

已有三份辨識稿時，可用[離線共識融合](docs/experiments.md#offline-consensus-fusion)比較文字變化。[彙總結果](docs/benchmarks.md#three-draft-fusion)也列出退步情形。

已有會議逐字稿時，建議先檢查[講者歸屬](docs/benchmarks.md#speaker-comparison)，再比較融合前後的文字。[二次裁決](docs/benchmarks.md#second-pass-results)與 [TinyASR 提示](docs/benchmarks.md#tinyasr-on-apple-m4)目前僅有研究結果。

### 本機會議校對

`scripts/transcribe_meeting.py` 可重播已有 turns 的辨識 JSON。標準 16 kHz 單聲道 PCM16 WAV 可直接匯入，其他 WAV、M4A、MP3 需 ffmpeg。OpenCC s2tw 產生台灣繁體顯示稿，保留原稿。用瀏覽器開啟終端機列出的 127.0.0.1 網址，儲存後可匯出 TXT、Markdown、SRT 和 JSON。請將錄音與校對資料保存在倉庫外。

```bash
work="$HOME/meeting-review"
.venv/bin/python scripts/transcribe_meeting.py run "$work/input.wav" --from-benchmark-json "$work/prediction.json" --out-dir "$work/session"
.venv/bin/python scripts/transcribe_meeting.py review "$work/session/session.json"
# 儲存後按 Ctrl+C 停止伺服器，再執行匯出。
.venv/bin/python scripts/transcribe_meeting.py export "$work/session/session.json" --out-dir "$work/exports"
```

### 3. 重現公開 `AISHELL-4` 流程、環境檢查與產生乾淨部署包

```bash
# 檢查 GPU/CPU 環境（於 GPU 節點下載前可加 --require-cuda 強制檢查；
# 在 Colab 可再加 --require-gpu "NVIDIA L4"，換成其他 GPU 型號也會停止）
.venv/bin/python deploy/cuda/check_env.py --out /tmp/env_check.json

# 下載並切分 5 組公開 AISHELL-4 切片（需網際網路）
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# 於 M4 執行 smoke_45s 並與公開 Ground Truth 計分
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json

# 選用：MLX 與 CUDA Cohere 後端的重複生成防護（輸出會多一個 "cohere_guard" 報告）
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/overlap_3m.wav /tmp/overlap_3m_guard.json \
  --allow-online --overwrite --cohere-guard

# 產出乾淨遠端 GPU / Colab 部署包（不含私有資料、實際 .env 或 .git）
.venv/bin/python scripts/export_deploy_bundle.py --out /tmp/asr_deploy_bundle.tar.gz
```

Colab L4 Notebook、`start_vllm_cohere.sh` 與 `run_gputw_benchmark.sh` 詳細步驟請見 [`deploy/cuda/README.md`](./deploy/cuda/README.md)。

---

## 公開測試實測與限制（`AISHELL-4`）

25 分鐘真實會議中，**2B 的字元錯誤率比 Nano 低 5.15 個百分點**，處理時間約為 Nano 的兩倍。兩者都輸出 6 個講者標籤，參考為 7 個。

Apple M4（32 GB），Cohere 6-bit + Senko。每組執行一次，處理時間不含初始化。錯誤率越低越好。

| 切片 | 模型 | 處理秒數 | 講者參考／輸出 | CER | cpCER | DER ±0.25 s |
|---|---|---:|---:|---:|---:|---:|
| `smoke_45s` | 2B | 1.54 | 7/1 | 29.03% | 48.39% | 5.56% |
| `short_4m` | 2B | 8.11 | 7/3 | 14.98% | 17.31% | 2.95% |
| `short_4m` | Nano | 3.34 | 7/3 | 19.94% | 21.15% | 3.15% |
| `overlap_3m` | 2B | 6.60 | 5/3 | 32.28% | 38.31% | 21.60% |
| `overlap_3m` | Nano | 2.99 | 5/3 | 30.61% | 35.06% | 21.37% |
| `medium_25m` | 2B | 53.17 | 7/6 | 20.74% | 28.52% | 8.77% |
| `medium_25m` | Nano | 25.87 | 7/6 | 25.89% | 32.77% | 8.59% |
| `long_60m_synthetic` | 2B | 135.04 | 12/10 | 23.91% | 43.35% | 16.98% |
| `long_60m_synthetic` | Nano | 61.31 | 12/10 | 23.05% | 41.87% | 16.99% |

60 分鐘為兩場會議串接的壓力測試，僅用於觀察長音訊處理。部分切片共用音源，請勿合併計算平均準確率。

**NVIDIA L4 無防護基準（P-003B）**

兩個模型都搭配 Senko。每組暖機一次後測量三次，表中列出平均處理秒數與字元錯誤率（CER）。三次評分一致。M4 表格採單次測量，兩平台的模型精度和執行環境也不同。在 [L4 實測環境](./docs/experiments.md#p-003b-baseline) 中，Senko 使用 CPU 執行部分特徵提取與分群工作。

| 切片 | Nano 秒 | Nano CER | 2B 秒 | 2B CER |
|---|---:|---:|---:|---:|
| `smoke_45s` | 1.52 | 45.16% | 2.92 | 29.03% |
| `short_4m` | 3.48 | 19.84% | 5.57 | 14.78% |
| `overlap_3m` | 6.09 | 37.94% | 6.72 | 32.28% |

4 分鐘片段中，Nano 較快，2B 的 CER 低 5.06 個百分點。3 分鐘多人重疊片段中，2B 和 Nano 分別連續重複雙字片語 42 和 59 次。詳見[跨平台對照與限制](./docs/benchmarks.md#p-003b-comparison-with-m4)。

**P-004 L4 實驗**　在另一批啟用 `--cohere-guard` 的測試中，重疊片段的 2B CER 從 32.28% 降至 26.35%，插入錯誤從 100 次降至 37 次。Nano 保留原文，CER 維持 37.94%。另以每批 16 個音訊分塊執行 2B，25 分鐘片段的 Torch 峰值顯存降低 35.8%，60 分鐘合成壓測耗時 73.18 秒。

**[P-006B L4 複測](./docs/benchmarks.md#p-006b-l4-regression)** 共 10 組、22 次正式測量，[允許連網，CUDA 環境也與前次不同](./docs/experiments.md#p-006b-runtime)。同一段 3 分鐘重疊語音中，2B 開啟防護後，CER 再次從 32.28% 降至 26.35%，但平均處理時間從 7.05 秒增至 10.50 秒，DER（±0.25 秒）也從 21.12% 升至 21.73%。在 25 分鐘會議中，每批分塊上限從 46 降到 16，Torch 峰值顯存從 9.043 降至 5.805 GiB，平均處理時間從 16.97 秒增至 22.96 秒。

[完整 15 組 M4 結果、NVIDIA L4 實測數據與限制](./docs/benchmarks.md) 包含 pyannote、VibeVoice、Hybrid，以及分別在兩個平台量測的 [M4](./docs/benchmarks.md#repetition-guard-opt-in) 與 [CUDA L4](./docs/benchmarks.md#cuda-repetition-guard-opt-in) 選用重複生成防護。[重現步驟](./docs/experiments.md) 可在本機產生預測與評分。公開報告只列彙總數據。

---

## 相關文件、貢獻與授權狀態

- [架構設計（Architecture）](./docs/architecture.md) · [評測與驗證矩陣（Benchmarks）](./docs/benchmarks.md)
- [實驗設計（Experiments）](./docs/experiments.md) · [開發路線圖（Roadmap）](./docs/roadmap.md)
- [CUDA 部署指南（Deployment）](./deploy/cuda/README.md) · [貢獻指南（Contributing）](./CONTRIBUTING.md)
- [授權狀態與第三方聲明（Third-Party Notices）](./THIRD_PARTY_NOTICES.md)

本專案自有程式碼採用 [Apache License 2.0](./LICENSE)。第三方軟體、模型及資料集適用各自的授權條款，詳見[第三方聲明](./THIRD_PARTY_NOTICES.md)。
