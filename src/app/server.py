"""Loopback-only (127.0.0.1) HTTP server and HTML UI for P-009C v0.1 meeting review."""

from __future__ import annotations

import copy
import html
import json
import re
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.app.session import (
    FORMAT_EXTENSIONS,
    VALID_EXPORT_FORMATS,
    VALID_LAYERS,
    apply_client_update,
    compute_workload_stats,
    load_session,
    revert_all_edits,
    save_session_atomic,
    write_export,
)

ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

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
    --muted: #57606a;
    --accent: #0969da;
    --warn-bg: #fff8c5;
    --warn-border: #d4a72c;
    --active: #ddf4ff;
    --deleted-bg: #ffebe9;
    --danger: #cf222e;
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
    z-index: 20;
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }}
  .top-row, .controls, .toolbar, .speaker-bar, .export-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  .top-row {{ justify-content: space-between; }}
  .controls, .toolbar {{ margin-top: 8px; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .banner {{
    margin-top: 8px;
    padding: 8px 12px;
    border-radius: 6px;
    border: 1px solid var(--warn-border);
    background: var(--warn-bg);
    font-size: 13px;
  }}
  audio {{ flex: 1 1 320px; height: 36px; }}
  button, select, input[type="text"] {{
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
  }}
  button {{ cursor: pointer; }}
  button:hover {{ background: #eef1f4; }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }}
  button.primary:hover {{ opacity: 0.92; }}
  button.active-tab {{ background: #dbeafe; border-color: var(--accent); font-weight: 600; }}
  button.danger {{ color: var(--danger); }}
  main {{ max-width: 1180px; margin: 16px auto; padding: 0 16px 48px; }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 14px;
  }}
  .panel h2 {{ margin: 0 0 8px 0; font-size: 14px; color: var(--muted); }}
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
  tr.deleted-row {{ background: var(--deleted-bg); opacity: 0.85; }}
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
  .readonly-text {{
    white-space: pre-wrap;
    font-size: 14px;
    line-height: 1.5;
    padding: 4px 2px;
  }}
  .badge {{
    display: inline-block;
    font-size: 11px;
    color: var(--muted);
    background: #eef1f4;
    border-radius: 10px;
    padding: 1px 6px;
    margin-top: 4px;
  }}
  .actions {{ display: flex; flex-direction: column; gap: 4px; }}
  #statusMsg {{ font-size: 13px; color: #0550ae; margin-left: 8px; }}
  #timeBadge {{ font-variant-numeric: tabular-nums; font-weight: 600; min-width: 68px; }}
  .spk-row {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 6px; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div>
      <h1>{title}</h1>
      <div class="meta" id="sessionMeta">載入中…</div>
    </div>
    <div class="toolbar">
      <button class="primary" onclick="saveSession()">儲存工作階段</button>
      <button class="danger" onclick="revertAll()">全部還原至顯示稿</button>
      <span id="statusMsg"></span>
    </div>
  </div>
  <div id="displayBanner" class="banner" style="display:none;"></div>
  <div class="controls">
    <audio id="player" controls preload="metadata" src="/audio"></audio>
    <span id="timeBadge">0.00s</span>
    <button onclick="setRate(0.75)">0.75x</button>
    <button onclick="setRate(1.0)">1.0x</button>
    <button onclick="setRate(1.25)">1.25x</button>
    <button onclick="stopSegment()">停止播放</button>
    <span style="margin-left:auto;" class="meta">檢視稿層：</span>
    <button id="tab-edited" class="active-tab" onclick="setLayer('edited')">校訂稿</button>
    <button id="tab-display" onclick="setLayer('display')">顯示稿</button>
    <button id="tab-raw" onclick="setLayer('raw')">原稿</button>
  </div>
</header>
<main>
  <section class="panel">
    <h2>講者管理（非破壞性：改名／合併／取消合併）</h2>
    <div id="speakerList"></div>
    <div class="speaker-bar" style="margin-top:8px;">
      <input type="text" id="newSpeakerId" placeholder="新增匿名講者代號（例 SPEAKER_03）" style="width:230px;">
      <button onclick="addSpeaker()">+ 新增講者</button>
      <span class="meta" style="margin-left:12px;">合併：</span>
      <select id="mergeSrc"></select>
      <span>→</span>
      <select id="mergeDst"></select>
      <button onclick="mergeSpeakers()">合併講者</button>
    </div>
  </section>

  <section class="panel">
    <h2>匯出（不會覆寫評估 GT，JSON 永遠保留三層）</h2>
    <div class="export-bar">
      <label class="meta">匯出稿層：
        <select id="exportLayer">
          <option value="edited">校訂稿（edited，缺值退回顯示稿）</option>
          <option value="display">顯示稿（display）</option>
          <option value="raw">原稿（raw）</option>
        </select>
      </label>
      <button onclick="exportFmt('txt')">匯出 TXT</button>
      <button onclick="exportFmt('md')">匯出 Markdown</button>
      <button onclick="exportFmt('srt')">匯出 SRT</button>
      <button onclick="exportFmt('json')">匯出 JSON</button>
      <span id="exportResult" class="meta"></span>
    </div>
  </section>

  <table>
    <thead>
      <tr>
        <th style="width:92px">試聽 / 時間</th>
        <th style="width:155px">講者（可改派單句）</th>
        <th>逐字稿內容</th>
        <th style="width:110px">操作</th>
      </tr>
    </thead>
    <tbody id="rows"></tbody>
  </table>
</main>

<script>
const REVIEW_TOKEN = {review_token_json};
let session = null;
let stats = null;
let isDirty = false;
let currentLayer = "edited";
let stopAt = null;
let playingId = null;
const player = document.getElementById("player");
const timeBadge = document.getElementById("timeBadge");
const statusMsg = document.getElementById("statusMsg");

function setStatus(msg) {{ statusMsg.textContent = msg; }}
function markDirty(msg) {{ isDirty = true; setStatus(msg || "有未儲存變更"); }}
function setRate(r) {{ player.playbackRate = r; }}
function stopSegment() {{ stopAt = null; playingId = null; player.pause(); renderHighlight(); }}

function fmtTime(sec) {{
  const totalCs = Math.round(Math.max(0, Number(sec || 0)) * 100);
  const h = Math.floor(totalCs / 360000);
  const remH = totalCs % 360000;
  const m = Math.floor(remH / 6000);
  const remM = remH % 6000;
  const s = Math.floor(remM / 100);
  const cs = remM % 100;
  const mmss = String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0") + "." + String(cs).padStart(2, "0");
  return h > 0 ? String(h).padStart(2, "0") + ":" + mmss : mmss;
}}

function resolveCanonical(spkId) {{
  let cur = spkId;
  const seen = new Set();
  while (cur) {{
    if (seen.has(cur)) {{
      throw new Error("Speaker merge cycle detected involving " + cur);
    }}
    seen.add(cur);
    const meta = session.speakers[cur];
    if (!meta || !meta.merged_into) break;
    cur = meta.merged_into;
  }}
  return cur;
}}

function speakerDisplayLabel(spkId) {{
  const canon = resolveCanonical(spkId);
  const meta = session.speakers[canon];
  return (meta && meta.display_name) ? meta.display_name : canon;
}}

function playTurn(turn) {{
  playingId = turn.id;
  stopAt = Number(turn.end);
  player.currentTime = Math.max(0, Number(turn.start));
  player.play();
  renderHighlight();
}}

player.addEventListener("timeupdate", () => {{
  timeBadge.textContent = fmtTime(player.currentTime);
  if (stopAt !== null && player.currentTime >= stopAt) {{
    player.pause();
    stopAt = null;
    playingId = null;
    renderHighlight();
  }}
}});

function setLayer(layer) {{
  currentLayer = layer;
  ["edited", "display", "raw"].forEach(l => {{
    document.getElementById("tab-" + l).classList.toggle("active-tab", l === layer);
  }});
  renderTable();
}}

function renderHighlight() {{
  document.querySelectorAll("#rows tr").forEach(tr => {{
    tr.classList.toggle("active-row", tr.dataset.tid === playingId);
  }});
}}

function renderHeader() {{
  const src = session.source || {{}};
  const st = session.settings || {{}};
  document.getElementById("sessionMeta").textContent =
    "來源：" + (src.input_filename || "") +
    " ｜ 版本：" + (session.version_tag || "v1") +
    " ｜ 時長：" + Number(src.audio_seconds || 0).toFixed(2) + "s" +
    " ｜ 段落：" + session.turns.length +
    " ｜ 人工修訂：" + (stats ? (stats.text_edited_turns + " 改字 / " + stats.explicitly_deleted_turns + " 刪除 / " + stats.speaker_reassigned_turns + " 改派") : "0");
  const banner = document.getElementById("displayBanner");
  if (st.display_warning) {{
    banner.style.display = "block";
    banner.textContent = "顯示層提示：" + st.display_warning + "（目前轉換器：" + (st.display_converter || "unknown") + "）";
  }} else {{
    banner.style.display = "none";
  }}
}}

function renderSpeakers() {{
  const box = document.getElementById("speakerList");
  box.innerHTML = "";
  const ids = Object.keys(session.speakers).sort();
  ids.forEach(id => {{
    const meta = session.speakers[id];
    const row = document.createElement("div");
    row.className = "spk-row";
    const tag = document.createElement("strong");
    tag.textContent = id;
    const inp = document.createElement("input");
    inp.type = "text";
    inp.value = meta.display_name || id;
    inp.onchange = e => {{
      const v = e.target.value.trim();
      if (v) {{ meta.display_name = v; renderTable(); markDirty("有未儲存變更"); }}
    }};
    row.append(tag, document.createTextNode(" 顯示名："), inp);
    if (meta.merged_into) {{
      const info = document.createElement("span");
      info.className = "badge";
      info.textContent = "已併入 → " + meta.merged_into;
      const btn = document.createElement("button");
      btn.textContent = "取消合併";
      btn.onclick = () => {{ meta.merged_into = null; syncEffectiveSpeakers(); render(); markDirty("有未儲存變更"); }};
      row.append(info, btn);
    }}
    box.appendChild(row);
  }});
  const srcSel = document.getElementById("mergeSrc");
  const dstSel = document.getElementById("mergeDst");
  srcSel.innerHTML = ""; dstSel.innerHTML = "";
  ids.forEach(id => {{
    const o1 = document.createElement("option"); o1.value = id; o1.textContent = id; srcSel.appendChild(o1);
    const o2 = document.createElement("option"); o2.value = id; o2.textContent = id; dstSel.appendChild(o2);
  }});
  if (ids.length > 1) dstSel.selectedIndex = 1;
}}

function syncEffectiveSpeakers() {{
  session.turns.forEach(t => {{
    const chosen = t.speaker_override || t.original_speaker;
    t.speaker = resolveCanonical(chosen);
  }});
}}

function addSpeaker() {{
  const inp = document.getElementById("newSpeakerId");
  const id = inp.value.trim();
  if (!id) return;
  if (!session.speakers[id]) {{
    session.speakers[id] = {{ display_name: id, merged_into: null }};
    inp.value = "";
    render();
    markDirty("已新增講者（尚未儲存）");
  }}
}}

function mergeSpeakers() {{
  const src = document.getElementById("mergeSrc").value;
  const dst = document.getElementById("mergeDst").value;
  if (!src || !dst || src === dst) {{ setStatus("來源與目標講者必須不同"); return; }}
  const prevTarget = session.speakers[src].merged_into;
  session.speakers[src].merged_into = dst;
  try {{
    resolveCanonical(src);
    syncEffectiveSpeakers();
    render();
    markDirty("已合併 " + src + " → " + dst + "（尚未儲存）");
  }} catch (err) {{
    session.speakers[src].merged_into = prevTarget;
    setStatus("拒絕循環合併");
  }}
}}

function renderTable() {{
  const tbody = document.getElementById("rows");
  tbody.innerHTML = "";
  const speakerIds = Object.keys(session.speakers).sort();
  session.turns.forEach(t => {{
    const tr = document.createElement("tr");
    tr.dataset.tid = t.id;
    const isDeleted = (currentLayer === "edited" && t.edited === "");
    if (t.id === playingId) tr.classList.add("active-row");
    if (isDeleted) tr.classList.add("deleted-row");

    const tdPlay = document.createElement("td");
    const btn = document.createElement("button");
    btn.textContent = "▶ " + fmtTime(t.start);
    btn.onclick = () => playTurn(t);
    const dur = document.createElement("div");
    dur.className = "meta";
    dur.textContent = fmtTime(t.end);
    tdPlay.append(btn, dur);

    const tdSpk = document.createElement("td");
    const sel = document.createElement("select");
    speakerIds.forEach(sid => {{
      const opt = document.createElement("option");
      opt.value = sid;
      opt.textContent = speakerDisplayLabel(sid) + " (" + sid + ")";
      if ((t.speaker_override || t.original_speaker) === sid) opt.selected = true;
      sel.appendChild(opt);
    }});
    sel.onchange = e => {{
      t.speaker_override = (e.target.value === t.original_speaker) ? null : e.target.value;
      syncEffectiveSpeakers();
      renderTable();
      markDirty("有未儲存變更");
    }};
    tdSpk.appendChild(sel);
    const eff = document.createElement("div");
    eff.className = "badge";
    eff.textContent = "有效：" + speakerDisplayLabel(t.speaker) + (t.speaker_override ? "（已改派）" : "");
    tdSpk.appendChild(eff);

    const tdTxt = document.createElement("td");
    if (currentLayer === "edited") {{
      const ta = document.createElement("textarea");
      ta.value = (t.edited === null) ? t.display : t.edited;
      if (t.edited === "") ta.placeholder = "（已明確刪除；輸入文字可恢復）";
      const tag = document.createElement("div");
      tag.className = "badge";
      const refreshTag = () => {{
        if (t.edited === null) {{
          tag.style.display = "none";
          tag.textContent = "";
        }} else {{
          tag.style.display = "inline-block";
          tag.textContent = t.edited === "" ? "已明確刪除" : "已人工修改";
        }}
      }};
      refreshTag();
      ta.oninput = e => {{
        t.edited = (e.target.value === t.display) ? null : e.target.value;
        tr.classList.toggle("deleted-row", t.edited === "");
        refreshTag();
        markDirty("有未儲存變更");
      }};
      tdTxt.append(ta, tag);
    }} else {{
      const div = document.createElement("div");
      div.className = "readonly-text";
      div.textContent = currentLayer === "raw" ? t.raw : t.display;
      tdTxt.appendChild(div);
    }}

    const tdAct = document.createElement("td");
    tdAct.className = "actions";
    if (currentLayer === "edited") {{
      const btnDel = document.createElement("button");
      btnDel.textContent = "明確刪除";
      btnDel.className = "danger";
      btnDel.onclick = () => {{ t.edited = ""; renderTable(); markDirty("有未儲存變更"); }};
      const btnRev = document.createElement("button");
      btnRev.textContent = "還原顯示稿";
      btnRev.onclick = () => {{ t.edited = null; t.speaker_override = null; syncEffectiveSpeakers(); renderTable(); markDirty("有未儲存變更"); }};
      tdAct.append(btnDel, btnRev);
    }} else {{
      tdAct.textContent = "唯讀層";
      tdAct.className = "meta";
    }}

    tr.append(tdPlay, tdSpk, tdTxt, tdAct);
    tbody.appendChild(tr);
  }});
}}

function render() {{
  renderHeader();
  renderSpeakers();
  renderTable();
}}

async function loadInitial() {{
  const res = await fetch("/api/session");
  const data = await res.json();
  session = data.session;
  stats = data.stats;
  isDirty = false;
  render();
}}

async function saveSession() {{
  setStatus("儲存中…");
  const res = await fetch("/api/save", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json", "X-Review-Token": REVIEW_TOKEN }},
    body: JSON.stringify({{
      schema_version: session.schema_version,
      speakers: session.speakers,
      turns: session.turns.map(t => ({{
        id: t.id,
        edited: t.edited,
        speaker_override: t.speaker_override
      }}))
    }})
  }});
  const data = await res.json();
  if (!res.ok) {{ setStatus("儲存失敗：" + (data.error || res.status)); return false; }}
  session = data.session;
  stats = data.stats;
  isDirty = false;
  render();
  setStatus("已儲存");
  return true;
}}

async function revertAll() {{
  if (!window.confirm("確定要清除所有人工校訂與講者改派，還原至顯示稿與原始講者？")) {{
    return;
  }}
  const res = await fetch("/api/revert-all", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json", "X-Review-Token": REVIEW_TOKEN }},
    body: JSON.stringify({{}})
  }});
  const data = await res.json();
  if (!res.ok) {{ setStatus("還原失敗：" + (data.error || res.status)); return; }}
  session = data.session;
  stats = data.stats;
  isDirty = false;
  render();
  setStatus("已全部還原至顯示稿與原始講者");
}}

async function exportFmt(fmt) {{
  const out = document.getElementById("exportResult");
  if (isDirty) {{
    out.textContent = "偵測到未儲存變更，先儲存後匯出…";
    const ok = await saveSession();
    if (!ok) {{
      out.textContent = "儲存失敗，已取消匯出以避免匯出舊資料";
      return;
    }}
  }}
  const layer = document.getElementById("exportLayer").value;
  out.textContent = "匯出中…";
  const res = await fetch("/api/export", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json", "X-Review-Token": REVIEW_TOKEN }},
    body: JSON.stringify({{ layer, format: fmt }})
  }});
  const data = await res.json();
  if (!res.ok) {{ out.textContent = "匯出失敗：" + (data.error || res.status); return; }}
  out.textContent = "已匯出：" + data.filename + "（" + data.layer + "，" + data.bytes + " bytes）";
}}

loadInitial();
</script>
</body>
</html>
"""


class ReviewAppState:
    """Thread-safe in-memory state backed by one local session JSON and WAV file."""

    def __init__(self, session_path: Path, audio_path: Path, *, title: str = "P-009C 本機會議逐字稿校對") -> None:
        self.session_path = session_path.resolve()
        self.audio_path = audio_path.resolve()
        self.title = title
        self._lock = threading.Lock()
        self.session = load_session(self.session_path)
        if not self.audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {self.audio_path}")

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"session": self.session, "stats": compute_workload_stats(self.session)}

    def save_update(self, incoming: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            updated = apply_client_update(self.session, incoming)
            save_session_atomic(updated, self.session_path, overwrite=True)
            self.session = updated
            return {"session": self.session, "stats": compute_workload_stats(self.session)}

    def revert_all(self) -> dict[str, Any]:
        with self._lock:
            reverted = copy.deepcopy(self.session)
            revert_all_edits(reverted)
            save_session_atomic(reverted, self.session_path, overwrite=True)
            self.session = reverted
            return {"session": self.session, "stats": compute_workload_stats(self.session)}

    def export_file(self, *, layer: str, fmt: str) -> dict[str, Any]:
        if layer not in VALID_LAYERS:
            raise ValueError(f"Unsupported layer {layer!r}")
        if fmt not in VALID_EXPORT_FORMATS:
            raise ValueError(f"Unsupported format {fmt!r}")
        with self._lock:
            export_dir = self.session_path.parent / "exports"
            ext = FORMAT_EXTENSIONS[fmt]
            safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", self.session_path.stem).strip("._") or "meeting"
            filename = f"{safe_stem}.{layer}.{ext}"
            out_path = export_dir / filename
            byte_count = write_export(self.session, out_path, layer=layer, fmt=fmt, overwrite=True)
            preview = out_path.read_text(encoding="utf-8")[:500]
            return {
                "path": str(out_path),
                "filename": filename,
                "layer": layer,
                "format": fmt,
                "bytes": byte_count,
                "content_preview": preview,
            }


def create_review_server(
    session_path: Path,
    audio_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    title: str = "P-009C 本機會議逐字稿校對",
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server for local transcript review."""
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Review server must bind to loopback only (127.0.0.1/localhost), got {host!r}")
    state = ReviewAppState(session_path, audio_path, title=title)
    review_token = secrets.token_hex(24)
    page_bytes = _HTML_TEMPLATE.format(
        title=html.escape(title),
        review_token_json=json.dumps(review_token),
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _allowed_host_headers(self) -> set[str]:
            bound_port = int(self.server.server_address[1])
            allowed = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}"}
            if bound_port == 80:
                allowed.update({"127.0.0.1", "localhost"})
            return allowed

        def _allowed_origins(self) -> set[str]:
            bound_port = int(self.server.server_address[1])
            origins = {f"http://127.0.0.1:{bound_port}", f"http://localhost:{bound_port}"}
            if bound_port == 80:
                origins.update({"http://127.0.0.1", "http://localhost"})
            return origins

        def _check_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if host_hdr not in self._allowed_host_headers():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Host header"})
                return False
            return True

        def _check_post_security(self) -> bool:
            token_hdr = (self.headers.get("X-Review-Token") or "").strip()
            if not token_hdr or not secrets.compare_digest(token_hdr, review_token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing or invalid review CSRF token"})
                return False
            origin_hdr = (self.headers.get("Origin") or "").strip().lower()
            if origin_hdr and origin_hdr not in self._allowed_origins():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden cross-origin request"})
                return False
            ct_raw = self.headers.get("Content-Type") or ""
            media_type = ct_raw.split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"})
                return False
            return True

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_json_body(self) -> dict[str, Any]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if length < 0 or length > 50 * 1024 * 1024:
                raise ValueError("Request body size out of bounds")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _serve_audio(self, *, head_only: bool = False) -> None:
            file_size = state.audio_path.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                match = _RANGE_RE.match(range_hdr.strip())
                if not match:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                start_s, end_s = match.groups()
                if start_s == "" and end_s == "":
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                if start_s == "":
                    suffix_len = int(end_s)
                    if suffix_len <= 0 or file_size == 0:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else file_size - 1
                if file_size == 0 or start >= file_size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                chunk_len = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(chunk_len))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if head_only:
                    return
                try:
                    with state.audio_path.open("rb") as fh:
                        fh.seek(start)
                        remaining = chunk_len
                        while remaining > 0:
                            buf = fh.read(min(65536, remaining))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            remaining -= len(buf)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if head_only:
                return
            try:
                with state.audio_path.open("rb") as fh:
                    while buf := fh.read(65536):
                        self.wfile.write(buf)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_HEAD(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if parsed.path == "/audio":
                self._serve_audio(head_only=True)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(page_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            if parsed.path == "/audio":
                self._serve_audio(head_only=False)
                return
            if parsed.path == "/api/session":
                self._send_json(HTTPStatus.OK, state.get_snapshot())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            if not self._check_post_security():
                return
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/save":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, state.save_update(body))
                    return
                if parsed.path == "/api/revert-all":
                    self._send_json(HTTPStatus.OK, state.revert_all())
                    return
                if parsed.path == "/api/export":
                    body = self._read_json_body()
                    res = state.export_file(
                        layer=str(body.get("layer", "edited")),
                        fmt=str(body.get("format", "txt")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.review_token = review_token  # type: ignore[attr-defined]
    return server
