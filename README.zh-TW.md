# Meeting ASR Benchmark（Apple Silicon 基準版）

[English](./README.md) | [繁體中文](./README.zh-TW.md)

本專案是一套可重現的多語者語音辨識（ASR）與語者分離（Speaker Diarization）評測架構，於 Apple Silicon 上比較「單一 Audio-LLM 聯合辨識」、「高速專用 ASR + 輕量 Diarization 解耦架構」以及「實驗性重疊觸發雙速混合分流（Hybrid Routing）」。

> **版本階段說明（第 1 / 4 里程碑）**：本節點確立 Apple Silicon 推論後端、中文 CJK UTF-8 對齊修補、對齊引擎、雙速混合分流原型與離線單元測試。正式量化評分工具、公開資料集驗證與跨平台部署將於後續節點加入。

---

## 架構總覽

```mermaid
flowchart TD
    A["16 kHz 單聲道 PCM WAV 輸入"] --> B["Fast Path: Cohere Transcribe 2 (2B / Nano MLX)\n+ 中文 UTF-8 / CTC 線性對齊修補"]
    A --> C["Fast Path 語者分離: Senko (CoreML CAM++) 或 pyannote"]
    B --> D["對齊引擎 (src/alignment/aligner.py)\n詞級重疊投票 + 停頓吸附 + 微孤島平滑"]
    C --> D
    D --> E{"重疊語音偵測\n(pyannote segmentation)" }
    E -- "低重疊 / 未觸發" --> F["輸出 Fast Path 多語者逐字稿"]
    E -- "實驗性 Hybrid: 預算內重疊區段" --> G["切片音訊 -> VibeVoice-ASR 4-bit MLX"]
    G --> H["CAM++ 聲紋餘弦映射 -> 視窗拼接"]
    H --> I["輸出 Hybrid 多語者逐字稿"]
```

### 後端支援與狀態

| 後端名稱 | 組成元件 | 本版狀態 | 目標硬體 |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | **已實作並通過離線測試** *（MLX 單段上限 59 分鐘）* | Apple Silicon MLX |
| `cohere-nano-senko` | `mlx-community/cohere-transcribe-2.0-nano-6bit` + `senko` | **已實作並通過離線測試** | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | `mlx-community/cohere-transcribe-2.0-6bit` + `senko` | **已實作並通過離線測試** | Apple Silicon MLX + CoreML |
| `cohere-2b-pyannote` | `mlx-community/cohere-transcribe-2.0-6bit` + `pyannote community-1` | **已實作並通過離線測試** *（需完成 HF 授權登入）* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + `pyannote` 重疊偵測 + `VibeVoice` + `CAM++` | **實驗性功能** *（成本／品質權衡驗證中）* | Apple Silicon MLX + CoreML |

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
│   └── routing/
│       ├── overlap_detector.py     # 輕量重疊視窗偵測與預算熔斷
│       └── hybrid_router.py        # WAV 切片、CAM++ 聲紋映射與回合拼接
├── scripts/
│   └── benchmark.py                # 統一 Apple Silicon CLI 評測入口
└── tests/
    └── test_pipeline.py            # 24 項離線單元測試（合成與模擬資料）
```

---

## 快速開始

### 1. 環境需求與事前準備
- **系統與硬體**：macOS Apple Silicon（`arm64`），建議具備 `16–32 GB` 統一記憶體（執行 4-bit 7B VibeVoice 需 8 GB 以上可用記憶體）。
- **工具鏈**：Python `>=3.12,<3.13` 與 `uv`。
- **音訊規格**：輸入必須為 `16 kHz` 單聲道 `16-bit PCM WAV`。
- **離線快取預設**：預設啟用 `HF_HUB_OFFLINE=1` 並讀取 `$XDG_CACHE_HOME/huggingface` 或 `~/.cache/huggingface`。首次下載模型請加上 `--allow-online`；若使用 `pyannote/speaker-diarization-community-1`，需先至 Hugging Face 頁面同意授權並執行 `hf auth login`。可複製 `.env.example` 為 `.env` 自訂 `HF_HOME`。

### 2. 安裝依賴與執行離線單元測試（不需私有資料或模型下載）

```bash
uv sync
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

預期結果：**24 項單元測試**全數通過（`OK`）。

### 3. 在本機 16 kHz 單聲道 WAV 上執行推論

```bash
# 查看所有 CLI 參數
.venv/bin/python scripts/benchmark.py --help

# Cohere Transcribe 2 2B (6-bit MLX) + Senko (CoreML CAM++)
.venv/bin/python scripts/benchmark.py cohere-2b-senko path/to/audio_16k.wav out_cohere_2b.json \
  --transcript-mode clean --senko-mer-cos 0.81 --allow-online --overwrite

# 實驗性雙速混合分流（Fast Path + pyannote 重疊偵測 + VibeVoice 局部重跑）
.venv/bin/python scripts/benchmark.py hybrid-cohere-vibevoice path/to/audio_16k.wav out_hybrid.json \
  --transcript-mode clean --max-fallback-ratio 0.25 --allow-online --overwrite
```

---

## 實驗結果與已知限制

- **尚無公開資料集量化數據**：自動化量化評分器與公開資料集基準將於後續里程碑納入；本公開版本不包含任何私人或內部錄音、逐字稿或內部統計數據。
- **`char_retention_ratio`（v1）計算範圍**：目前 Fast Path 統計對齊後相對於 ASR 原始輸出的非標點字元保留率；在 `hybrid-cohere-vibevoice` v1 中，此欄位沿用 Fast Path 數值，尚未拆出拼接前後對比指標。
- **混合分流成本權衡**：Fallback 重跑比例預設上限為 `max_fallback_ratio=0.25`，若 VibeVoice 視窗輸出為空則退回 Fast Path；單講者保護（`min_override_speakers=2`）與重複幻覺防護將於第 2 里程碑加入。
- **CI 設定**：`.github/workflows/ci.yml` 設定於 `macos-15` 執行鎖定依賴與 24 項離線測試（目前為本機預驗，尚未於遠端 GitHub Actions 實際執行）。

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
