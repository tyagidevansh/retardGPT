"""Dead-simple local A/B humor labeling UI for retardGPT DPO pairs.

Run:
  .venv/bin/python src/arena.py --candidates data/dpo/candidates.jsonl --out data/dpo/pairs.jsonl --port 8090
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>retardGPT humor arena</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: light-dark(#faf7f0, #191a1c);
    --card: light-dark(#fffdf8, #242629);
    --ink: light-dark(#1e1d1a, #f0eee9);
    --muted: light-dark(#6c685f, #a29f98);
    --line: light-dark(#d9d2c5, #3a3d42);
    --accent: light-dark(#2f5d8a, #7eb0e2);
    --win: light-dark(#216e39, #57c278);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: var(--bg);
    color: var(--ink);
    padding: 24px 16px 48px;
  }
  .wrap { max-width: 880px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid var(--line); padding-bottom: 12px; margin-bottom: 20px;
  }
  h1 { font-size: 18px; margin: 0; }
  .stats { font-size: 13px; color: var(--muted); }
  .prompt-box {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 16px; margin-bottom: 18px;
  }
  .turn { margin: 6px 0; line-height: 1.45; }
  .role { color: var(--accent); font-weight: 700; margin-right: 6px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 680px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 2px solid var(--line); border-radius: 10px;
    padding: 16px; text-align: left; color: var(--ink); font: inherit;
    cursor: pointer; transition: border-color 0.12s ease, transform 0.08s ease;
    white-space: pre-wrap; line-height: 1.5; min-height: 130px;
  }
  .card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .badge { font-size: 12px; color: var(--muted); margin-bottom: 8px; display: block; }
  .actions { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  button.sec {
    background: var(--card); border: 1px solid var(--line); border-radius: 8px;
    color: var(--ink); padding: 9px 14px; font: inherit; font-size: 13px; cursor: pointer;
  }
  button.sec:hover { border-color: var(--accent); }
  .hint { margin-top: 14px; font-size: 12px; color: var(--muted); }
  .scores { margin-top: 22px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }
  .win { color: var(--win); font-weight: 700; }
  .done { padding: 28px; text-align: center; background: var(--card); border: 1px solid var(--line); border-radius: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>retardGPT humor arena</h1>
    <div class="stats" id="stats">loading...</div>
  </header>
  <main id="app"></main>
  <div class="scores" id="scores"></div>
</div>
<script>
let current = null;
async function loadNext() {
  const res = await fetch('/api/next');
  const data = await res.json();
  document.getElementById('stats').textContent = `${data.labeled} labeled / ${data.remaining} left`;
  const sc = data.wins || {};
  const parts = Object.entries(sc).sort((a,b) => b[1]-a[1]).map(([k,v]) => `${k}: ${v}w`);
  document.getElementById('scores').textContent = parts.length ? 'blinded wins so far -> ' + parts.join(' | ') : 'pick the funnier reply. models are hidden until labeled.';
  const app = document.getElementById('app');
  if (!data.item) {
    current = null;
    app.innerHTML = `<div class="done"><h2>all done.</h2><p>${data.labeled} votes saved to pairs.jsonl. head back to chat so we can train DPO.</p></div>`;
    return;
  }
  current = data.item;
  const turns = current.messages.map(m => `<div class="turn"><span class="role">${m.role === 'user' ? 'you' : 'bot'}:</span>${escapeHtml(m.content)}</div>`).join('');
  app.innerHTML = `
    <div class="prompt-box">${turns}</div>
    <div class="grid">
      <button class="card" onclick="vote('a')"><span class="badge">option A (press A or left arrow)</span>${escapeHtml(current.a_text)}</button>
      <button class="card" onclick="vote('b')"><span class="badge">option B (press D or right arrow)</span>${escapeHtml(current.b_text)}</button>
    </div>
    <div class="actions">
      <button class="sec" onclick="vote('skip')">both suck / skip (S)</button>
      <button class="sec" onclick="vote('tie')">both good / tie (W)</button>
    </div>
    <div class="hint">shortcuts: A = left wins, D = right wins, S = both suck / skip, W = both good / tie. darker jokes are kept in the pool.</div>
  `;
}
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
async function vote(choice) {
  if (!current) return;
  const id = current.id;
  current = null;
  await fetch('/api/vote', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id, choice})
  });
  await loadNext();
}
document.addEventListener('keydown', (e) => {
  if (!current) return;
  const k = e.key.toLowerCase();
  if (k === 'a' || k === 'arrowleft') vote('a');
  else if (k === 'd' || k === 'arrowright') vote('b');
  else if (k === 's') vote('skip');
  else if (k === 'w') vote('tie');
});
loadNext();
</script>
</body>
</html>
"""


class VoteReq(BaseModel):
    id: int
    choice: str


def create_app(candidates_path: Path, out_path: Path, votes_log: Path) -> FastAPI:
    app = FastAPI()
    items = [json.loads(ln) for ln in candidates_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {it["id"]: it for it in items}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[int] = set()
    wins: Counter = Counter()
    if votes_log.exists():
        for ln in votes_log.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            v = json.loads(ln)
            seen_ids.add(v["id"])
            if v.get("winner_model"):
                wins[v["winner_model"]] += 1

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PAGE

    @app.get("/api/next")
    def get_next():
        rem = [it for it in items if it["id"] not in seen_ids]
        return {
            "labeled": len(seen_ids),
            "remaining": len(rem),
            "wins": dict(wins),
            "item": {
                "id": rem[0]["id"],
                "messages": rem[0]["messages"],
                "a_text": rem[0]["a_text"],
                "b_text": rem[0]["b_text"],
            } if rem else None,
        }

    @app.post("/api/vote")
    def post_vote(req: VoteReq):
        if req.id not in by_id:
            raise HTTPException(status_code=404, detail="Unknown pair id")
        if req.choice not in {"a", "b", "skip", "tie"}:
            raise HTTPException(status_code=400, detail="Invalid choice")
        it = by_id[req.id]
        seen_ids.add(req.id)
        winner_model: Optional[str] = None
        if req.choice in {"a", "b"}:
            if req.choice == "a":
                chosen, rejected = it["a_text"], it["b_text"]
                winner_model, loser_model = it["a_model"], it["b_model"]
            else:
                chosen, rejected = it["b_text"], it["a_text"]
                winner_model, loser_model = it["b_model"], it["a_model"]
            wins[winner_model] += 1
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "messages": it["messages"],
                    "chosen": chosen,
                    "rejected": rejected,
                    "winner_model": winner_model,
                    "loser_model": loser_model,
                }) + "\n")
        with votes_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": req.id, "choice": req.choice, "winner_model": winner_model}) + "\n")
        return {"ok": True}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/dpo/candidates.jsonl")
    parser.add_argument("--out", default="data/dpo/pairs.jsonl")
    parser.add_argument("--votes-log", default="data/dpo/votes.jsonl")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    app = create_app(Path(args.candidates), Path(args.out), Path(args.votes_log))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
