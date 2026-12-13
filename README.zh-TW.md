# Meeting ASR Benchmark（模組化跨平台架構與 AISHELL-4 公開測試集）

[English](./README.md) | [繁體中文](./README.zh-TW.md)

本專案提供模組化、跨平台的多語者語音辨識（ASR）與語者分離（Speaker Diarization）評測框架，支援 YAML 設定與 CLI 覆寫、中文 CJK UTF-8 對齊修補、實驗性重疊觸發雙速混合分流，以及可重現的公開 `AISHELL-4` 評測資料集流程。

> **版本階段說明（第 3 / 4 里程碑）**：本節點將單體腳本拆分為 `src/asr/`、`src/diarization/` 與 `src/pipeline/` 模組，於 `pyproject.toml` / `uv.lock` 隔離 macOS MLX/CoreML 相依，並加入公開 `AISHELL-4` 資料集管線與 **62 項**離線單元測試。Docker、Colab L4、GPUTW 腳本與常駐 GPU 併發壓測將於第 4 里程碑加入。

---

## 架構總覽

```mermaid
flowchart TD
    A["16 kHz 單聲道 PCM WAV 輸入"] --> B["Fast Path ASR\n(Cohere MLX / CUDA Transformers / vLLM HTTP)"]
    A --> C["Fast Path 語者分離\n(Senko CoreML/CUDA/CPU 或 pyannote)"]
    B --> D["對齊引擎 (src/alignment/aligner.py)\n詞級投票 + 停頓吸附 + 微孤島平滑"]
    C --> D
    D --> E{"實驗性 Hybrid 分流 (M4)\n重疊偵測 (pyannote)"}
    E -- "低重疊 / 未觸發" --> F["Fast Path 多語者逐字稿"]
    E -- "預算內且通過防呆" --> G["VibeVoice-ASR 4-bit MLX -> CAM++ 映射"]
    G --> H["Hybrid 逐字稿 + 採用率統計"]
    F --> I["scripts/score.py (CER / cpCER / DER)"]
    H --> I
```

### 後端與驗證狀態矩陣

| 後端名稱 | 組成元件 | 程式實作與測試狀態 | 硬體實測狀態 |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | 已實作並通過離線測試 *（MLX 上限 59 分鐘）* | Apple Silicon MLX *（公開大樣本實測待補）* |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | 已實作並通過離線測試 | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | 已實作並通過離線測試 | **M4 已實測公開 `AISHELL-4` `smoke_45s`** |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | 已實作並通過離線測試 *（需 HF 授權）* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote + VibeVoice + CAM++ | **實驗性功能** *（含幻覺防護與採用率指標）* | Apple Silicon 實驗性 |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` CUDA + Senko | 介面已實作並通過 Mock 測試 | **待 NVIDIA CUDA 實機驗證** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` CUDA + Senko | 介面已實作並通過 Mock 測試 | **待 NVIDIA CUDA 實機驗證** |
| `cohere-2b-vllm-senko` | vLLM OpenAI HTTP + Senko | 用戶端介面已實作並通過 Mock 測試 | **待 GPU / vLLM 伺服器實測** |

---

## 專案結構

```text
ASR/
├── .env.example                    # 本機快取與路徑設定範本
├── pyproject.toml                  # Python 3.12 相依（Darwin 條件標記與選用 [cuda] extra）
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # 第三方授權與來源
├── README.md / README.zh-TW.md
├── docs/                           # architecture.md, benchmarks.md, experiments.md, roadmap.md
├── configs/
│   ├── m4_default.yaml             # Apple M4 預設推論設定（支援 CLI 覆寫）
│   └── cuda_default.yaml           # CUDA / vLLM 預設設定（待實機驗證）
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 組公開 AISHELL-4 切片清單與 SHA-256 checksum
├── src/
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, vibevoice_mlx.py, cohere_vllm.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, aishell4.py
├── scripts/
│   ├── benchmark.py                # 統一跨平台 CLI（支援 `--config` YAML）
│   ├── prepare_aishell4.py         # 可重現下載與切分 AISHELL-4 公開切片
│   ├── build_gt_reviewer.py        # 單檔本機 HTML 音檔試聽／校對與 GT 工具
│   └── score.py                    # 批次計算 CER / cpCER / 區間交集 DER CLI
└── tests/                          # 共 62 項離線單元測試（pipeline, eval, refactor, aishell4）
```

---

## 快速開始

### 1. 環境需求
- **工具鏈**：Python `>=3.12,<3.13` 與 `uv`。
- **系統平台**：macOS Apple Silicon（`uv sync`）或 Linux（`uv sync` / `uv sync --extra cuda --no-dev`；CUDA 推論另需相容 NVIDIA GPU 與線上取得權重）。
- **音訊與快取**：`16 kHz` 單聲道 `16-bit PCM WAV`；預設啟用離線模式（`HF_HUB_OFFLINE=1`），首次抓取需加 `--allow-online`。

### 2. 安裝依賴與執行離線單元測試（無需私有資料或模型）

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

預期結果：**62 項單元測試**全數通過（`OK`）。Linux 環境匯入管線不會載入 `mlx`。

### 3. 準備公開 AISHELL-4 資料集與評分

```bash
# 自 Hugging Face 下載並前處理 5 組公開 AISHELL-4 測試切片（需網際網路）
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# 於 M4 執行 smoke_45s Fast Mode 推論
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite

# 針對公開 Ground Truth 計分
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json
```

---

## 公開測試實測與限制（`AISHELL-4`）

於 Apple M4（32 GB）以 `cohere-2b-senko`（`mlx-community/cohere-transcribe-2.0-6bit` 版號 `5084d9c`、`clean` 模式、`senko==0.2.2`、`mer_cos=0.81`）實測公開 `data/public/aishell4/audio/smoke_45s.wav`（`L_R004S01C01` 通道 `0`、`0.0–45.0s`、參考講者數 `7`、重疊率 `0.88%`）：

| 切片（`45.0s`） | 講者數 (Ref/Hyp) | 處理耗時 / `RTF` | MLX 峰值 | `CER`（編輯數/參考字數） | `cpCER` | `DER ±0.25s`（Missed / FA / Conf） | `DER 0s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke_45s`（M4 實測） | `7 / 1` | `1.54s` / `0.0343` | `2.12 GiB` | `29.03%` (`54/186`) | `48.39%` (`90/186`) | `5.56%` (`0.76%` / `0.29%` / `4.51%`, 分母 `31.46s`) | `18.67%` (分母 `37.76s`) |

**限制與揭露**：
- 此 45 秒遠距會議麥克風切片中，Senko 輸出 `1` 位講者（原始與合併後講者數皆為 `1`，參考為 `7` 位），使依講者歸屬計算的 `cpCER` 達 `48.39%`。其餘公開切片（`short_4m`、`overlap_3m`、`medium_25m` 與標記為 `stress_test_only` 之 `long_60m_synthetic`）尚待完整實機驗證。
- 本公開版本完全移除私人與內部錄音及未經授權之內部統計數據。
- CUDA 後端與 `.github/workflows/ci.yml`（`ubuntu-latest`）目前已完成本機 Mock 與離線預驗，尚未於 GitHub Actions 或實體 NVIDIA GPU 上執行。

---

## 相關文件與授權狀態

- [架構設計](./docs/architecture.md) · [評測矩陣](./docs/benchmarks.md) · [實驗方法](./docs/experiments.md) · [路線圖](./docs/roadmap.md)
- [貢獻指南](./CONTRIBUTING.md) · [授權與第三方聲明](./THIRD_PARTY_NOTICES.md)

本專案自有程式碼採用 [Apache License 2.0](./LICENSE)。第三方軟體、模型及資料集適用各自的授權條款，詳見[第三方聲明](./THIRD_PARTY_NOTICES.md)。
