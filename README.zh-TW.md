# Meeting ASR Benchmark（Apple Silicon ＋ 評測與品質防護版）

[English](./README.md) | [繁體中文](./README.zh-TW.md)

本專案是一套可重現的多語者語音辨識（ASR）與語者分離（Speaker Diarization）評測架構，於 Apple Silicon 上比較單一 Audio-LLM 與解耦快速 ASR + 專用 Diarization 及實驗性雙速混合分流架構。

> **版本階段說明（第 2 / 4 里程碑）**：本節點補齊 `CER` / `cpCER` / 時間區間交集 `DER` 量化評分器、本機 HTML 人工校對工具、Fast-vs-Hybrid 拆欄字數統計、重複幻覺熔斷護欄與有效採用率統計。跨平台模組拆分、公開資料集整合與 CUDA 部署將於第 3–4 里程碑加入。

---

## 架構總覽

```mermaid
flowchart TD
    A["16 kHz 單聲道 PCM WAV 輸入"] --> B["Fast Path: Cohere Transcribe 2 (2B / Nano MLX)\n+ 中文 UTF-8 / CTC 線性對齊修補"]
    A --> C["Fast Path 語者分離: Senko (CoreML CAM++) 或 pyannote"]
    B --> D["對齊引擎 (src/alignment/aligner.py)\n詞級投票 + 停頓吸附 + 微孤島平滑"]
    C --> D
    D --> E{"重疊偵測\n(pyannote segmentation)"}
    E -- "低重疊 / 未觸發" --> F["輸出 Fast Path 逐字稿"]
    E -- "實驗性 Hybrid: 預算內重疊區段" --> G["切片音訊 -> VibeVoice-ASR 4-bit MLX"]
    G --> H{"防呆檢查:\n>= 2 位講者且無重複幻覺"}
    H -- "不通過 / 單講者" --> I["退回 Fast Path 結果並計入浪費耗時"]
    H -- "通過" --> J["CAM++ 聲紋映射 -> 視窗拼接"]
    I --> K["最終輸出 + 採用率統計"]
    J --> K
    K --> L["scripts/score.py (CER / cpCER / DER)"]
```

### 後端支援與狀態

| 後端名稱 | 組成元件 | 本版狀態 | 目標硬體 |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | **已實作並通過離線測試** *（MLX 單段上限 59 分鐘）* | Apple Silicon MLX |
| `cohere-nano-senko` | `mlx-community/cohere-transcribe-2.0-nano-6bit` + `senko` | **已實作並通過離線測試** | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | `mlx-community/cohere-transcribe-2.0-6bit` + `senko` | **已實作並通過離線測試** | Apple Silicon MLX + CoreML |
| `cohere-2b-pyannote` | `mlx-community/cohere-transcribe-2.0-6bit` + `pyannote community-1` | **已實作並通過離線測試** *（需完成 HF 授權登入）* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + `pyannote` 重疊偵測 + `VibeVoice` + `CAM++` | **實驗性功能** *（已含防呆護欄與採用率統計，成本／品質評估中）* | Apple Silicon MLX + CoreML |

---

## 專案結構

```text
ASR/
├── .env.example                    # 本機快取與路徑設定範本（必要時複製為 .env）
├── pyproject.toml                  # 使用 uv 管理的 Python 3.12 相依套件
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # 第三方授權與來源
├── README.md / README.zh-TW.md
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md
│   ├── experiments.md
│   └── roadmap.md
├── src/
│   ├── asr/
│   │   └── cohere_patch.py         # 中文 UTF-8 byte-fallback 重組與 CTC 線性時間戳備援
│   ├── diarization/
│   │   └── pyannote_runner.py      # pyannote community-1（含 MPS -> CPU 自動回退）
│   ├── alignment/
│   │   └── aligner.py              # 最近鄰容差、停頓邊界吸附與微孤島平滑
│   ├── routing/
│   │   ├── overlap_detector.py     # 輕量重疊視窗偵測與預算熔斷
│   │   └── hybrid_router.py        # WAV 切片、CAM++ 映射、幻覺熔斷與採用率統計
│   └── eval/
│       └── metrics.py              # CER / cpCER / 區間交集 DER 與詞級視窗切片
├── scripts/
│   ├── benchmark.py                # 統一 Apple Silicon CLI 評測入口
│   ├── build_gt_reviewer.py        # 產出本機 HTML 音檔試聽／校對與 GT JSON 工具
│   └── score.py                    # 批次計算 CER / cpCER / DER 與跨界檢查 CLI
└── tests/
    ├── test_pipeline.py            # 核心對齊、修補、分流與幻覺防護單元測試
    └── test_eval.py                # CER / cpCER / DER、視窗切片與 CLI 驗證測試
```

---

## 快速開始

### 1. 環境需求與事前準備
- **系統與硬體**：macOS Apple Silicon（`arm64`），建議具備 `16–32 GB` 統一記憶體。
- **工具鏈**：Python `>=3.12,<3.13` 與 `uv`。
- **音訊規格**：輸入必須為 `16 kHz` 單聲道 `16-bit PCM WAV`。
- **離線快取預設**：預設 `HF_HUB_OFFLINE=1`；首次下載模型請加 `--allow-online`，`pyannote` 需先至 Hugging Face 頁面授權並執行 `hf auth login`。可複製 `.env.example` 為 `.env` 自訂 `HF_HOME`。

### 2. 安裝依賴與執行離線單元測試（不需私有資料或模型下載）

```bash
uv sync
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

預期結果：**46 項單元測試**全數通過（`OK`）。

### 3. 推論、產生 HTML 校對網頁與計分

```bash
# 執行 Cohere 2B + Senko 推論
.venv/bin/python scripts/benchmark.py cohere-2b-senko path/to/audio_16k.wav out_2b.json \
  --transcript-mode clean --senko-mer-cos 0.81 --allow-online --overwrite

# 產生區間校對網頁（例如 60s–135s）與可編輯草稿 JSON
.venv/bin/python scripts/build_gt_reviewer.py \
  --audio path/to/audio_16k.wav --seed out_2b.json \
  --out-html review.html --out-draft gt_draft.json \
  --window-start 60 --window-end 135

# 使用定稿 Ground Truth JSON 計算 CER / cpCER / DER
.venv/bin/python scripts/score.py gt_final.json out_2b.json \
  --window-start 60 --window-end 135 --collar 0.25 --out score_report.json
```

> 提示：`build_gt_reviewer.py` 匯出之草稿與最終 GT JSON 一律使用相對於 `--window-start` 的時間（`0s` 至 `window_end - window_start`），可直接搭配 `scripts/score.py --window-start/--window-end` 計分。預設將 `--audio` 視為與 `--seed` 同時間軸的完整音檔，因此 HTML 播放器會自動加上 `playback_offset = window_start`（跳至 `window_start + t.start` 並在 `window_start + t.end` 停止）；若 `--audio` 已事先裁切為從 `--window-start` 開始，請加傳 `--audio-is-cropped`（使 `playback_offset = 0s`）。

---

## 實驗結果與已知限制

- **評測工具已通過離線驗證，公開資料集基準待下個里程碑整合**：全數 46 項離線單元測試涵蓋 `CER`、`cpCER`、時間區間交集 `DER`、跨界警告、HTML 校對播放偏移／計分對齊、幻覺偵測與 CLI 參數驗證；公開資料集基準將於第 3 里程碑加入，本版不包含私人或內部會議統計。
- **公平切窗（`metrics.py`）**：具詞級時間戳的後端（`cohere-*`、`hybrid-*`）可於指定評測視窗內做詞級精準切片；僅具回合級時間戳的 `vibevoice` 在跨界時會發出警告，同時 `DER` 一律採時間區間嚴格交集計算。
- **CI 設定**：`.github/workflows/ci.yml` 設定於 `macos-15` 執行鎖定依賴與 46 項測試（目前僅完成本機預驗，尚未於 GitHub Actions 實際觸發）。

---

## 相關文件

- [系統架構設計（Architecture）](./docs/architecture.md)
- [評測與驗證狀態（Benchmarks）](./docs/benchmarks.md)
- [實驗設計與調校邏輯（Experiments）](./docs/experiments.md)
- [開發路線圖（Roadmap）](./docs/roadmap.md)
- [貢獻指南（Contributing）](./CONTRIBUTING.md)
- [授權狀態與第三方聲明（Third-Party Notices）](./THIRD_PARTY_NOTICES.md)

---

## 授權與免責聲明

本專案自有程式碼採用 [Apache License 2.0](./LICENSE)。第三方軟體、模型及資料集適用各自的授權條款，詳見[第三方聲明](./THIRD_PARTY_NOTICES.md)。
