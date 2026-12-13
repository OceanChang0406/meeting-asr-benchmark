"""Generate a standalone local HTML Ground Truth reviewer and editable JSON draft."""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import load_turns_from_benchmark_json

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --bg: #f6f8fa;
    --card: #ffffff;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #656d76;
    --accent: #0969da;
    --active: #ddf4ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Noto Sans TC", sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 10;
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
  }}
  .top-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }}
  h1 {{ margin: 0; font-size: 18px; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-top: 10px;
  }}
  audio {{ flex: 1 1 340px; height: 36px; }}
  button, label.file-btn {{
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 13px;
    cursor: pointer;
  }}
  button:hover, label.file-btn:hover {{ background: #eef1f4; }}
  button.primary {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
    font-weight: 600;
  }}
  button.primary:hover {{ opacity: 0.92; }}
  button.danger {{ color: #cf222e; }}
  main {{ max-width: 1120px; margin: 18px auto; padding: 0 16px 40px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 8px 10px;
    vertical-align: top;
    font-size: 13px;
  }}
  th {{ background: #f0f3f6; text-align: left; font-weight: 600; }}
  tr.active-row {{ background: var(--active); }}
  input[type="number"] {{ width: 76px; padding: 5px; border: 1px solid var(--border); border-radius: 4px; }}
  select {{ padding: 5px; border: 1px solid var(--border); border-radius: 4px; background: #fff; }}
  textarea {{
    width: 100%;
    min-height: 46px;
    padding: 6px;
    border: 1px solid var(--border);
    border-radius: 4px;
    font-family: inherit;
    font-size: 14px;
    line-height: 1.45;
    resize: vertical;
  }}
  .actions {{ display: flex; flex-direction: column; gap: 4px; }}
  .play-cell {{ white-space: nowrap; }}
  #timeBadge {{ font-variant-numeric: tabular-nums; font-weight: 600; min-width: 72px; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div>
      <h1>{title}</h1>
      <div class="meta">音檔：<code>{audio_name}</code> ｜ 起始偏移：{window_info}</div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button onclick="addSpeaker()">+ 新增講者</button>
      <label class="file-btn">匯入既有 JSON<input type="file" accept=".json" style="display:none" onchange="importJson(event)"></label>
      <button class="primary" onclick="downloadJson()">下載 Ground Truth JSON</button>
    </div>
  </div>
  <div class="controls">
    <audio id="player" controls preload="metadata" src="{audio_rel}"></audio>
    <span id="timeBadge">0.00s</span>
    <button onclick="setRate(0.75)">0.75x</button>
    <button onclick="setRate(1.0)">1.0x</button>
    <button onclick="setRate(1.25)">1.25x</button>
    <button onclick="stopSegment()">停止區段播放</button>
  </div>
</header>
<main>
  <table>
    <thead>
      <tr>
        <th style="width:68px">試聽</th>
        <th style="width:88px">開始 (s)</th>
        <th style="width:88px">結束 (s)</th>
        <th style="width:128px">講者</th>
        <th>逐字稿內容</th>
        <th style="width:92px">操作</th>
      </tr>
    </thead>
    <tbody id="rows"></tbody>
  </table>
  <div style="margin-top:12px;">
    <button onclick="insertRow(state.turns.length - 1)">+ 新增一列</button>
  </div>
</main>
<script id="seed-data" type="application/json">{payload_json}</script>
<script>
const state = JSON.parse(document.getElementById("seed-data").textContent);
const playbackOffset = Math.max(0, Number(state.playback_offset || 0));
const player = document.getElementById("player");
const timeBadge = document.getElementById("timeBadge");
const tbody = document.getElementById("rows");
let stopAt = null;
let playingIdx = null;

function collectSpeakers() {{
  const set = new Set(["SPEAKER_01", "SPEAKER_02"]);
  (state.speakers || []).forEach(s => s && set.add(s));
  state.turns.forEach(t => t.speaker && set.add(t.speaker));
  state.speakers = Array.from(set).sort();
}}

function setRate(r) {{ player.playbackRate = r; }}

function stopSegment() {{
  stopAt = null;
  playingIdx = null;
  player.pause();
  renderHighlight();
}}

function computePlaybackRange(turn) {{
  const start = Math.max(0, playbackOffset + Number(turn.start));
  const end = Math.max(start, playbackOffset + Number(turn.end));
  return {{ start, end }};
}}

function playSegment(idx) {{
  const t = state.turns[idx];
  if (!t) return;
  const range = computePlaybackRange(t);
  playingIdx = idx;
  stopAt = range.end;
  player.currentTime = range.start;
  player.play();
  renderHighlight();
}}

player.addEventListener("timeupdate", () => {{
  const rel = Math.max(0, player.currentTime - playbackOffset).toFixed(2) + "s";
  timeBadge.textContent = playbackOffset > 0
    ? rel + " (音檔 " + player.currentTime.toFixed(2) + "s)"
    : rel;
  if (stopAt !== null && player.currentTime >= stopAt) {{
    player.pause();
    stopAt = null;
    playingIdx = null;
    renderHighlight();
  }}
}});

function renderHighlight() {{
  tbody.querySelectorAll("tr").forEach((tr, idx) => {{
    tr.classList.toggle("active-row", idx === playingIdx);
  }});
}}

function addSpeaker() {{
  collectSpeakers();
  let n = state.speakers.length + 1;
  let candidate = "SPEAKER_" + String(n).padStart(2, "0");
  while (state.speakers.includes(candidate)) {{
    n += 1;
    candidate = "SPEAKER_" + String(n).padStart(2, "0");
  }}
  state.speakers.push(candidate);
  render();
}}

function insertRow(afterIdx) {{
  const prev = state.turns[afterIdx] || {{ start: 0, end: 1, speaker: state.speakers[0] || "SPEAKER_01" }};
  const next = state.turns[afterIdx + 1];
  const s = Number(prev.end || 0);
  const e = next ? Math.max(s + 0.5, Number(next.start)) : s + 2.0;
  state.turns.splice(afterIdx + 1, 0, {{
    start: Number(s.toFixed(2)),
    end: Number(e.toFixed(2)),
    speaker: prev.speaker || "SPEAKER_01",
    text: ""
  }});
  render();
}}

function deleteRow(idx) {{
  state.turns.splice(idx, 1);
  render();
}}

function render() {{
  collectSpeakers();
  tbody.innerHTML = "";
  state.turns.forEach((t, idx) => {{
    const tr = document.createElement("tr");
    if (idx === playingIdx) tr.classList.add("active-row");

    const tdPlay = document.createElement("td");
    tdPlay.className = "play-cell";
    const btnPlay = document.createElement("button");
    btnPlay.textContent = "▶ 播放";
    btnPlay.onclick = () => playSegment(idx);
    tdPlay.appendChild(btnPlay);

    const tdS = document.createElement("td");
    const inpS = document.createElement("input");
    inpS.type = "number"; inpS.step = "0.05"; inpS.value = t.start;
    inpS.onchange = e => {{ t.start = Number(e.target.value); }};
    tdS.appendChild(inpS);

    const tdE = document.createElement("td");
    const inpE = document.createElement("input");
    inpE.type = "number"; inpE.step = "0.05"; inpE.value = t.end;
    inpE.onchange = e => {{ t.end = Number(e.target.value); }};
    tdE.appendChild(inpE);

    const tdSpk = document.createElement("td");
    const sel = document.createElement("select");
    state.speakers.forEach(spk => {{
      const opt = document.createElement("option");
      opt.value = spk; opt.textContent = spk;
      if (t.speaker === spk) opt.selected = true;
      sel.appendChild(opt);
    }});
    sel.onchange = e => {{ t.speaker = e.target.value; }};
    tdSpk.appendChild(sel);

    const tdTxt = document.createElement("td");
    const ta = document.createElement("textarea");
    ta.value = t.text || "";
    ta.oninput = e => {{ t.text = e.target.value; }};
    tdTxt.appendChild(ta);

    const tdAct = document.createElement("td");
    tdAct.className = "actions";
    const btnIns = document.createElement("button");
    btnIns.textContent = "+ 下方插入";
    btnIns.onclick = () => insertRow(idx);
    const btnDel = document.createElement("button");
    btnDel.textContent = "刪除";
    btnDel.className = "danger";
    btnDel.onclick = () => deleteRow(idx);
    tdAct.append(btnIns, btnDel);

    tr.append(tdPlay, tdS, tdE, tdSpk, tdTxt, tdAct);
    tbody.appendChild(tr);
  }});
}}

function downloadJson() {{
  const cleanedTurns = state.turns
    .map(t => ({{
      start: Number(Number(t.start).toFixed(3)),
      end: Number(Number(t.end).toFixed(3)),
      speaker: t.speaker || "SPEAKER_01",
      text: (t.text || "").trim()
    }}))
    .filter(t => t.end > t.start && t.text.length > 0)
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const out = {{
    audio: state.audio,
    window_start: state.window_start,
    window_end: state.window_end,
    turns: cleanedTurns
  }};
  const blob = new Blob([JSON.stringify(out, null, 2) + "\\n"], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = state.audio.replace(/\\.wav$/i, "") + "_gt.json";
  a.click();
  URL.revokeObjectURL(url);
}}

function importJson(ev) {{
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const parsed = JSON.parse(reader.result);
      if (Array.isArray(parsed.turns)) {{
        state.turns = parsed.turns;
        render();
      }}
    }} catch (err) {{
      alert("JSON 格式解析失敗：" + err);
    }}
  }};
  reader.readAsText(file, "utf-8");
}}

render();
</script>
</body>
</html>
"""


def compute_playback_offset(window_start: float | None, audio_is_cropped: bool = False) -> float:
    """Return the audio seek offset (seconds) corresponding to relative timestamp 0.0."""
    if audio_is_cropped or window_start is None:
        return 0.0
    return max(0.0, float(window_start))


def compute_playback_range(
    turn_start: float,
    turn_end: float,
    playback_offset: float = 0.0,
) -> tuple[float, float]:
    """Map window-relative [turn_start, turn_end] to player [start, stop_at] seconds."""
    offset = max(0.0, float(playback_offset))
    start = max(0.0, offset + float(turn_start))
    end = max(start, offset + float(turn_end))
    return (round(start, 3), round(end, 3))


def build_reviewer_payload(
    audio_name: str,
    turns: list[dict],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
    audio_is_cropped: bool = False,
) -> tuple[dict, dict]:
    """Build window-relative draft JSON payload and HTML reviewer state payload."""
    draft_payload = {
        "audio": audio_name,
        "window_start": window_start,
        "window_end": window_end,
        "turns": turns,
    }
    playback_offset = compute_playback_offset(window_start, audio_is_cropped=audio_is_cropped)
    html_payload = {
        **draft_payload,
        "audio_is_cropped": bool(audio_is_cropped),
        "playback_offset": playback_offset,
    }
    return draft_payload, html_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="Target 16kHz WAV file")
    parser.add_argument("--seed", type=Path, required=True, help="Seed benchmark JSON file")
    parser.add_argument("--out-html", type=Path, required=True, help="Output HTML reviewer path")
    parser.add_argument("--out-draft", type=Path, default=None, help="Optional editable GT draft JSON path")
    parser.add_argument("--window-start", type=float, default=None, help="Seed start offset in source audio (s)")
    parser.add_argument("--window-end", type=float, default=None, help="Seed end offset in source audio (s)")
    parser.add_argument(
        "--audio-is-cropped",
        action="store_true",
        help=(
            "Set when --audio is pre-cropped to start at --window-start (playback offset = 0s). "
            "By default --audio is treated as the full recording matching the --seed timeline."
        ),
    )
    parser.add_argument("--title", type=str, default="ASR Ground Truth Reviewer")
    args = parser.parse_args()

    if args.window_start is not None and args.window_start < 0:
        parser.error("--window-start must be >= 0")
    if args.window_end is not None and args.window_end <= 0:
        parser.error("--window-end must be > 0")
    if args.window_start is not None and args.window_end is not None and args.window_start >= args.window_end:
        parser.error("--window-start must be < --window-end")

    seed_data = json.loads(args.seed.read_text(encoding="utf-8"))
    turns = load_turns_from_benchmark_json(
        seed_data,
        window_start=args.window_start,
        window_end=args.window_end,
    )

    draft_payload, html_payload = build_reviewer_payload(
        args.audio.name,
        turns,
        window_start=args.window_start,
        window_end=args.window_end,
        audio_is_cropped=args.audio_is_cropped,
    )

    if args.out_draft is not None:
        args.out_draft.parent.mkdir(parents=True, exist_ok=True)
        args.out_draft.write_text(json.dumps(draft_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    audio_rel = os.path.relpath(args.audio.resolve(), args.out_html.resolve().parent)
    playback_offset = float(html_payload["playback_offset"])
    if args.window_start is not None or args.window_end is not None:
        mode_note = (
            f"預裁視窗音檔，播放偏移 +{playback_offset:g}s"
            if args.audio_is_cropped
            else f"完整音檔，播放偏移 +{playback_offset:g}s"
        )
        window_info = f"{args.window_start}s – {args.window_end}s（{mode_note}）"
    else:
        window_info = "整段音檔（0s 起）"
    safe_json = json.dumps(html_payload, ensure_ascii=False).replace("</", "<\\/")
    rendered = _HTML_TEMPLATE.format(
        title=html.escape(args.title),
        audio_name=html.escape(args.audio.name),
        window_info=html.escape(window_info),
        audio_rel=html.escape(audio_rel),
        payload_json=safe_json,
    )
    args.out_html.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
