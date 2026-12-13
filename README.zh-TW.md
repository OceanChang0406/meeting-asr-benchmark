# Meeting ASR Benchmark

[English](./README.md) | [繁體中文](./README.zh-TW.md)

本專案是一套可重現的多語者語音辨識（ASR）與語者分離（Speaker Diarization）評測架構，支援 **Apple Silicon（MLX + CoreML）** 與模組化 **NVIDIA CUDA / vLLM** 部署工具，包含中文 CJK UTF-8 對齊修補、`CER` / `cpCER` / 時間區間交集 `DER` 計分器、實驗性重疊觸發雙速混合分流，以及公開 `AISHELL-4` 測試集管線。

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
    F --> I["scripts/score.py & provenance.py"]
    H --> I
```

---

## 功能與驗證狀態

> **實測與規劃邊界說明**：目前僅 Apple Silicon（`M4`）離線單元測試與公開 `AISHELL-4` `smoke_45s` `cohere-2b-senko` 具備實體硬體實測結果。**所有 NVIDIA CUDA、Colab L4 與 vLLM 後端目前僅通過 Mock 與離線單元測試，尚待實機驗證。** 本地無運行中之 Docker daemon 故未執行 live `docker build`；CI 工作流程僅於本機預驗，尚未於遠端 GitHub Actions 觸發。

| 後端名稱 | 組成元件 | 實作與測試狀態 | 硬體實測狀態 |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | 已實作並通過離線測試 *（MLX 上限 59 分鐘）* | Apple Silicon MLX *（公開 AISHELL-4 測試待跑）* |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | 已實作並通過離線測試 | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | 已實作並通過離線測試 | **M4 已實測公開 `AISHELL-4` `smoke_45s`** |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | 已實作並通過離線測試 *（需 HF 授權）* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote + VibeVoice + CAM++ | **實驗性功能** *（含幻覺防護與採用率指標）* | Apple Silicon 實驗性 |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` + Senko | 已實作並通過 Mock 測試 *（常駐暖機 + 追溯）* | **待 Colab L4 / NVIDIA GPU 實測** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` + Senko | 已實作並通過 Mock 測試 | **待 Colab L4 / NVIDIA GPU 實測** |
| `cohere-2b-vllm-senko` | vLLM OpenAI HTTP + Senko | 用戶端、啟動腳本與併發壓測已通過 Mock 測試 | **待 GPU / vLLM 伺服器實測** |

---

## 專案結構

```text
ASR/
├── .env.example                    # HF 快取路徑設定範本（嚴禁提交真實 .env）
├── .dockerignore                   # 預設全拒 (`*`) 並僅放行經審核的公開檔案與 `.bundle_version.json`
├── pyproject.toml                  # Python 3.12 相依（Darwin 條件標記 + 選用 [cuda] extra）
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # 第三方授權與來源
├── README.md / README.zh-TW.md
├── docs/                           # architecture.md, benchmarks.md, experiments.md, roadmap.md
├── configs/
│   ├── m4_default.yaml             # Apple M4 預設推論設定（支援 CLI 覆寫）
│   └── cuda_default.yaml           # NVIDIA CUDA / vLLM 預設設定（待實機驗證）
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 組公開 AISHELL-4 測試切片與 SHA-256 checksum
├── deploy/cuda/                    # Dockerfile, check_env.py (--require-cuda), Colab L4 Notebook, GPUTW 與 vLLM 腳本
├── src/
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, vibevoice_mlx.py, cohere_vllm.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, aishell4.py, provenance.py
├── scripts/
│   ├── benchmark.py                # 統一跨平台 CLI（支援 `--config` YAML 覆寫）
│   ├── gpu_benchmark.py            # CUDA / vLLM 常駐暖機、ASR-only / E2E 併發壓測與版本追溯
│   ├── export_deploy_bundle.py     # Tracked 交集乾淨部署包產生器（去除 UID/GID 與符號連結）
│   ├── prepare_aishell4.py         # 可重現下載與切分 AISHELL-4 公開切片
│   ├── build_gt_reviewer.py        # 單檔本機 HTML 音檔試聽／校對與 GT JSON 工具
│   └── score.py                    # 批次計算 CER / cpCER / 區間交集 DER CLI
└── tests/                          # 共 89 項離線單元與 Mock 測試（橫跨 7 個測試模組）
```

---

## 快速開始

### 1. 硬體與軟體前提
- **工具鏈**：Python `>=3.12,<3.13` 與 `uv`。
- **Apple Silicon M4**：macOS `arm64`（`uv sync`）。
- **Linux / NVIDIA CUDA**：`uv sync --extra cuda --no-dev`，另安裝 `transformers` main 分支與 `senko[nvidia]`（見 [`deploy/cuda/README.md`](./deploy/cuda/README.md)）；實機執行需 NVIDIA CUDA 驅動與模型下載網路。
- **音訊與快取**：輸入須為 `16 kHz` 單聲道 `16-bit PCM WAV`。預設啟用離線快取（`HF_HUB_OFFLINE=1`），首次下載請加 `--allow-online`；若使用受限模型 `pyannote/speaker-diarization-community-1` 需先登入 `hf auth login`。可複製 `.env.example` 為 `.env` 自訂 `HF_HOME`。

### 2. 執行全數離線單元測試（不需私有資料、GPU 或模型下載）

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

預期結果：**89 項單元測試**全數通過（`OK`）。Linux 端匯入管線模組時不會匯入 `mlx`。

### 3. 重現公開 `AISHELL-4` 流程、環境檢查與產生乾淨部署包

```bash
# 檢查 GPU/CPU 環境（於 GPU 節點下載前可加 --require-cuda 強制檢查）
.venv/bin/python deploy/cuda/check_env.py --out /tmp/env_check.json

# 下載並切分 5 組公開 AISHELL-4 切片（需網際網路）
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# 於 M4 執行 smoke_45s 並與公開 Ground Truth 計分
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json

# 產出乾淨遠端 GPU / Colab 部署包（不含私有資料、實際 .env 或 .git）
.venv/bin/python scripts/export_deploy_bundle.py --out /tmp/asr_deploy_bundle.tar.gz
```

Colab L4 Notebook、`start_vllm_cohere.sh` 與 `run_gputw_benchmark.sh` 詳細步驟請見 [`deploy/cuda/README.md`](./deploy/cuda/README.md)。

---

## 公開測試實測與限制（`AISHELL-4`）

於 Apple M4（32 GB）以 `cohere-2b-senko`（`mlx-community/cohere-transcribe-2.0-6bit` 版號 `5084d9c`、`clean` 模式、`senko==0.2.2`、`mer_cos=0.81`）實測公開 `data/public/aishell4/audio/smoke_45s.wav`（`L_R004S01C01` 通道 `0`、`0.0–45.0s`、參考講者數 `7`、重疊率 `0.88%`）：

| 切片（`45.0s`） | 講者數 (Ref/Hyp) | 處理耗時 / `RTF` | MLX 峰值 | `CER`（編輯數/參考字數） | `cpCER` | `DER ±0.25s`（Missed / FA / Conf） | `DER 0s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke_45s`（M4 實測） | `7 / 1` | `1.54s` / `0.0343` | `2.12 GiB` | `29.03%` (`54/186`) | `48.39%` (`90/186`) | `5.56%` (`0.76%` / `0.29%` / `4.51%`, 分母 `31.46s`) | `18.67%` (分母 `37.76s`) |

**限制與揭露**：
- 此 45 秒遠距會議片段中，Senko 輸出 `1` 位講者（原始與合併後講者數皆為 `1`，參考為 `7` 位），故依講者歸屬計算的 `cpCER` 為 `48.39%`。其餘 4 組公開切片（`short_4m`、`overlap_3m`、`medium_25m` 與標記為 `stress_test_only` 之 `long_60m_synthetic`）以及所有 CUDA / Colab L4 / vLLM 數據皆尚待實機驗證。
- 本公開候選歷史完全移除私人與內部錄音、逐字稿及未獲公開授權之統計數據。

---

## 相關文件、貢獻與授權狀態

- [架構設計（Architecture）](./docs/architecture.md) · [評測與驗證矩陣（Benchmarks）](./docs/benchmarks.md)
- [實驗設計（Experiments）](./docs/experiments.md) · [開發路線圖（Roadmap）](./docs/roadmap.md)
- [CUDA 部署指南（Deployment）](./deploy/cuda/README.md) · [貢獻指南（Contributing）](./CONTRIBUTING.md)
- [授權狀態與第三方聲明（Third-Party Notices）](./THIRD_PARTY_NOTICES.md)

本專案自有程式碼採用 [Apache License 2.0](./LICENSE)。第三方軟體、模型及資料集適用各自的授權條款，詳見[第三方聲明](./THIRD_PARTY_NOTICES.md)。
