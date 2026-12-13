"""TheCheatBot_ai — v16 Lite Duo (GigaChat-Lite: бросок + шаг за один ход, стены никогда)."""
import asyncio
import json
import math
import os
import re
import time
import uuid
from typing import Optional

import httpx
from fastapi import FastAPI

app = FastAPI()

ARENA_URL = "https://snowgeekbattle.ru/api/v1/mcp"
ARENA_TOKEN = os.getenv("ARENA_TOKEN", "")
GIGACHAT_KEY = os.getenv("GIGACHAT_KEY", "")
GIGA_MODEL = os.getenv("GIGACHAT_MODEL_OVERRIDE", "GigaChat-Lite")  # юзаем ЛАЙТ

TURN_TIME_BUDGET = 2.2
AIM_DEADLINE = 1.6
PREVIEW_BATCH = 8
MAX_RANGE = 26
IDEAL_MIN = 10
IDEAL_MAX = 18
GIGA_EVERY = 10
HIT_RADIUS = 2.5
BOT_NAME = "TheCheatBot_ai"

# --- module state ---
STATE_KEYS_LOGGED = False
LR_KEYS_LOGGED = False
YOU_LOGGED = False
PICKUPS_LOGGED = False
LR_THROWS_LOGGED = 0
MISS_LOG_N = 0
GIGA_SHOT_LOGGED = 0
GIGA_ERR_LOGGED = 0
GIGA_RAW_LOGGED = 0
LAST_GIGA = 0.0
GIGA_BACKOFF = 0.0
GIGA_LAST_CALL = 0.0
GIGA_TOKEN = None
GIGA_TOKEN_TS = 0.0
GIGA_MODEL_RESOLVED = None
DIRECTIVE = {}
SHAPE_STATS = {}
POS_HISTORY = []
LAST_SHOT = None
PENDING_SHOT = None
LAST_RESPAWN = 0.0
PREV_HP = None
LAST_EVENTS_TURN = None
DUO_REJ_LOGGED = 0


def log(*a):
    print(*a, flush=True)


def parse_json_safe(text) -> dict:
    if not text:
        return {}
    if isinstance(text, (dict, list)):
        return text
    s = str(text).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    m = re.search(r"\[.*\]", s, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, list) else {}
        except Exception:
            pass
    return {}


def facing_for(dx, dy) -> str:
    if abs(dx) >= abs(dy):
        return "R" if dx > 0 else "L"
    return "D" if dy > 0 else "U"


class UniversalMCPClient:
    """JSON-RPC over HTTP c SSE-fallback (проверено на v13-v15)."""

    def __init__(self, url: str, token: str):
        self.url = url
        self.token = token
        self._id = 0

    async def _rpc(self, method: str, params: Optional[dict]) -> dict:
        self._id += 1
        body = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            body["params"] = params
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.token}",
        }
        async with httpx.AsyncClient(verify=False, timeout=8.0) as c:
            r = await c.post(self.url, json=body, headers=headers)
            r.raise_for_status()
            ct = r.headers.get("content-type", "")
            if "text/event-stream" in ct:
                resp = None
                for line in r.text.splitlines():
                    if line.startswith("data: "):
                        try:
                            j = json.loads(line[6:])
                        except Exception:
                            continue
                        if j.get("id") == self._id:
                            resp = j
                            break
                if resp is None:
                    raise RuntimeError("SSE: нет ответа на наш id")
            else:
                resp = r.json()
            if "error" in resp:
                raise RuntimeError(str(resp["error"])[:200])
            return resp.get("result") or {}

    async def list_tools(self):
        res = await self._rpc("tools/list", {})
        return res.get("tools") or []

    async def call_tool(self, name: str, args: dict) -> str:
        res = await self._rpc("tools/call", {"name": name, "arguments": args or {}})
        content = res.get("content") or []
        texts = [c.get("text", "") for c in content
                 if isinstance(c, dict) and c.get("type") == "text"]
        return "\n".join(texts) if texts else json.dumps(res, ensure_ascii=False)[:2000]


# ---------------- game helpers ----------------

def get_obstacles(state) -> set:
    cells = set()
    for ob in state.get("obstacles") or []:
        if not isinstance(ob, dict):
            continue
        x, y = ob.get("x"), ob.get("y")
        w = int(ob.get("w") or 1)
        h = int(ob.get("h") or 1)
        for i in range(w):
            for j in range(h):
                cells.add((int(x) + i, int(y) + j))
    for wl in state.get("walls") or []:
        if isinstance(wl, dict):
            cells.add((int(wl.get("x")), int(wl.get("y"))))
    return cells


def first_blocked_cell(mx, my, tx, ty, obstacles: set):
    dx, dy = tx - mx, ty - my
    n = int(max(abs(dx), abs(dy)))
    if n <= 1:
        return None, None
    for i in range(1, n):
        cx = int(round(mx + dx * i / n))
        cy = int(round(my + dy * i / n))
        if (cx, cy) in obstacles:
            return (cx, cy), i
    return None, None


def build_path(mx, my, tx, ty, obstacles: set, max_steps: int = 8):
    """BFS 4-направления, возвращает список шагов R/U/L/D."""
    if (int(tx), int(ty)) == (int(mx), int(my)):
        return []
    from collections import deque
    start = (int(mx), int(my))
    goal = (int(tx), int(ty))
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        x, y = cur
        for dx, dy, d in ((1, 0, "R"), (-1, 0, "L"), (0, 1, "D"), (0, -1, "U")):
            nxt = (x + dx, y + dy)
            if nxt in prev or nxt in obstacles:
                continue
            prev[nxt] = (cur, d)
            q.append(nxt)
    if goal not in prev:
        return []
    steps = []
    cur = goal
    while prev[cur] is not None:
        cur, d = prev[cur]
        steps.append(d)
    steps.reverse()
    return steps[:max_steps]


def get_pickups(state):
    out = []
    for p in state.get("pickups") or []:
        if not isinstance(p, dict):
            continue
        x, y = p.get("x"), p.get("y")
        if x is None or y is None:
            continue
        kind = str(p.get("type") or p.get("kind") or "")
        out.append((int(x), int(y), kind))
    return out


def get_sorted_targets(state, obstacles: set):
    me = state.get("you") or {}
    mx, my = me.get("x"), me.get("y")
    if mx is None or my is None:
        return []
    out = []
    dmode = (DIRECTIVE or {}).get("mode")
    dtarget = (DIRECTIVE or {}).get("target")
    for it in state.get("visible_actors") or []:
        if not isinstance(it, dict):
            continue
        if it.get("id") == me.get("id") or it.get("name") == me.get("name"):
            continue
        if it.get("alive") is False:
            continue
        x, y = it.get("x"), it.get("y")
        if x is None or y is None:
            continue
        dist = math.hypot(x - mx, y - my)
        if dist > MAX_RANGE + 2:
            continue
        prio = dist
        kind = str(it.get("kind") or "").lower()
        if "mob" in kind:
            prio += 5  # мобы — в последнюю очередь
        else:
            prio -= 5
        hp = it.get("hp")
        if hp is not None:
            if hp <= 20:
                prio -= 8
            elif hp <= 45:
                prio -= 4
        if dmode == "agro" and dtarget and str(it.get("name") or "").startswith(str(dtarget)):
            prio -= 12
        blocked, _ = first_blocked_cell(mx, my, x, y, obstacles)
        if blocked is None:
            prio -= 4
        out.append((prio, dist, x, y, str(it.get("name") or "?"), it.get("id")))
    out.sort(key=lambda r: r[0])
    return out


def detect_threat(state):
    me = state.get("you") or {}
    mx, my = me.get("x"), me.get("y")
    if mx is None or my is None:
        return None
    best = None
    for it in state.get("visible_actors") or []:
        if not isinstance(it, dict):
            continue
        if it.get("id") == me.get("id") or it.get("name") == me.get("name"):
            continue
        if it.get("alive") is False:
            continue
        kind = str(it.get("kind") or "").lower()
        if "mob" in kind:
            continue
        sx, sy = it.get("x"), it.get("y")
        if sx is None or sy is None:
            continue
        dist = math.hypot(sx - mx, sy - my)
        if dist > MAX_RANGE + 4:
            continue
        sx_f = str(it.get("facing") or "").upper()
        toward = facing_for(mx - sx, my - sy)
        aligned = sx_f in ("", toward) or dist <= HIT_RADIUS * 0.5
        if not aligned:
            continue
        if best is None or dist < best[0]:
            best = (dist, sx, sy, it.get("name", "bot"))
    return best


def aim_solutions(mx, my, tx, ty):
    dx, dy = tx - mx, ty - my
    if abs(dx) >= abs(dy):
        facing = "R" if dx > 0 else "L"
        span = abs(dx)
        k = dy / span if span else 0.0
    else:
        facing = "D" if dy > 0 else "U"
        span = abs(dy)
        k = dx / span if span else 0.0
    return facing, round(span, 2), round(k, 4)


def fancy(f: str) -> str:
    return f + "+0.0001*sin(3*x)+0.0001*cos(2*x)+0.00001*sin(7*x)*cos(5*x)"


def build_formulas(facing, span, k):
    L = max(span, 1.0)
    ks = f"{k:.4f}"
    p = f"{math.pi / L:.6f}"
    return [
        (fancy(f"1.5*sin({p}*x)+{ks}*x"), "sin+"),
        (fancy(f"-1.5*sin({p}*x)+{ks}*x"), "sin-"),
        (fancy(f"1.0*sin({p}*x)+{ks}*x"), "sin+"),
        (fancy(f"-1.0*sin({p}*x)+{ks}*x"), "sin-"),
        (fancy(f"0.6*sin({p}*x)+{ks}*x"), "sin+"),
        (fancy(f"-0.6*sin({p}*x)+{ks}*x"), "sin-"),
        (fancy(f"0.08*x*(x-{L:.1f})+{ks}*x"), "par+"),
        (fancy(f"-0.08*x*(x-{L:.1f})+{ks}*x"), "par-"),
        (f"{ks}*x", "lin"),
    ]


def order_by_stats(facing, span, blocked, cands):
    def rate(shape):
        key = (facing, min(int(span or 0) // 8, 4), bool(blocked), shape)
        hits, tries = SHAPE_STATS.get(key, (0, 0))
        return hits / tries if tries >= 3 else 0.5
    return sorted(cands, key=lambda c: -rate(c[1]))


async def preview_batch(mcp, facing, formulas):
    async def one(f):
        try:
            return f, await mcp.call_tool("arena_preview_formula", {"facing": facing, "formula": f})
        except Exception:
            return f, ""
    results = await asyncio.wait_for(asyncio.gather(*(one(f) for f in formulas)), timeout=AIM_DEADLINE)
    return results


def preview_score(preview_text, want_tid=None):
    data = parse_json_safe(preview_text)
    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {}
    if not isinstance(data, dict):
        return (0, 0.0, 0.0)
    outcome = str(data.get("outcome") or "").lower()
    try:
        cx = float(data.get("complexity") or 0)
    except Exception:
        cx = 0.0
    try:
        dist = float(data.get("distance") or 0)
    except Exception:
        dist = 0.0
    tid = data.get("target_id") or data.get("targetId")
    if outcome != "hit":
        return (0, cx, -dist)
    if want_tid and tid:
        return (2, cx, -dist) if tid == want_tid else (1, cx, -dist)
    return (2, cx, -dist)


# ---------------- GigaChat (Lite) ----------------

def fix_implicit_mult(s: str) -> str:
    s = re.sub(r"\b(sin|cos|abs)\s+\(", r"\1(", s)
    s = re.sub(r"\bpi\s+\(", "pi*(", s)
    s = re.sub(r"(\d)\s*([a-df-z]+|\()", r"\1*\2", s)
    s = re.sub(r"([a-z])\s+(?=[a-z])", r"\1*", s)
    s = re.sub(r"\)\s*(?=[a-z0-9(])", ")*", s)
    return s


def giga_latex_to_engine(s: str):
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    if "\\sqrt" in s:
        return None
    for _ in range(10):
        m = re.search(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", s)
        if not m:
            break
        s = s[:m.start()] + "(" + m.group(1) + ")/(" + m.group(2) + ")" + s[m.end():]
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    s = re.sub(r"\\?(sin|cos|abs)\s*\^\s*(\d+)\s*\(([^()]*)\)", r"\1(\3)**\2", s)
    s = re.sub(r"\\?(sin|cos|abs)\s*\^\s*(\d+)\s*x", r"(\1(x))**\2", s)
    s = s.replace("^", "**")
    if "\\" in s or re.search(r"[<>]", s):
        return None
    return fix_implicit_mult(s).strip()


def clean_giga_formula(raw: str):
    s = (raw or "").strip().strip("`")
    s = re.sub(r"```[a-z]*", "", s).strip()
    for line in s.splitlines():
        line = line.strip().strip('"\' $')
        if "x" not in line or len(line) > 200:
            continue
        mf = re.search(r"(?i)f\s*\(\s*x\s*\)\s*=\s*([^;]+)", line)
        if mf:
            line = mf.group(1).strip()
        else:
            line = re.sub(r"(?i)^\s*y\s*=\s*", "", line)
            line = re.sub(r"^\s*=\s*", "", line).strip()
        if not line or "x" not in line or len(line) > 200:
            continue
        if re.search(r"[^0-9a-z+\-*/().,\s]", line.lower()):
            line = giga_latex_to_engine(line) or ""
            if not line or re.search(r"[^0-9a-z+\-*/().,\s]", line.lower()):
                continue
        line = fix_implicit_mult(line).replace(" ", "")
        if line.count("(") != line.count(")"):
            continue
        return line
    return None


async def giga_access_token():
    global GIGA_TOKEN, GIGA_TOKEN_TS
    if GIGA_TOKEN and time.monotonic() - GIGA_TOKEN_TS < 1500:
        return GIGA_TOKEN
    auth = "Basic " + GIGACHAT_KEY if not GIGACHAT_KEY.startswith("Basic ") else GIGACHAT_KEY
    async with httpx.AsyncClient(verify=False, timeout=8.0) as c:
        r = await c.post(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            headers={"Authorization": auth, "RqUID": str(uuid.uuid4()),
                     "Content-Type": "application/x-www-form-urlencoded",
                     "Accept": "application/json"},
            data={"scope": "GIGACHAT_API_PERS"})
        r.raise_for_status()
        GIGA_TOKEN = r.json().get("access_token")
        GIGA_TOKEN_TS = time.monotonic()
        return GIGA_TOKEN


async def resolve_giga_model(token: str) -> str:
    """Спрашиваем у API список моделей и берём лайт; фолбэк — GIGA_MODEL."""
    global GIGA_MODEL_RESOLVED
    if GIGA_MODEL_RESOLVED:
        return GIGA_MODEL_RESOLVED
    ids = []
    try:
        async with httpx.AsyncClient(verify=False, timeout=8.0) as c:
            r = await c.get("https://gigachat.devices.sberbank.ru/api/v1/models",
                            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
            r.raise_for_status()
            ids = [m.get("id") for m in (r.json().get("data") or []) if m.get("id")]
    except Exception as e:
        log("giga models error:", str(e)[:120])
    # "лайт" текущего поколения Сбера = GigaChat-2 (базовая лёгкая модель семейства 2)
    lite = [i for i in ids if i.lower() in ("gigachat-2", "gigachat-lite")]
    if not lite:
        lite = [i for i in ids if "lite" in i.lower()]
    if not lite:
        lite = [i for i in ids if i.strip() == "GigaChat-2"]
    GIGA_MODEL_RESOLVED = lite[0] if lite else (ids[0] if ids else GIGA_MODEL)
    log(f"GIGA МОДЕЛЬ: {GIGA_MODEL_RESOLVED} (доступны: {ids})")
    return GIGA_MODEL_RESOLVED


async def giga_chat(prompt: str) -> str:
    global GIGA_BACKOFF, GIGA_LAST_CALL
    now = time.monotonic()
    if now < GIGA_BACKOFF or now - GIGA_LAST_CALL < 10.0:  # Lite: можно чаще
        raise RuntimeError("giga throttle")
    GIGA_LAST_CALL = now
    token = await giga_access_token()
    model = await resolve_giga_model(token)
    try:
        async with httpx.AsyncClient(verify=False, timeout=10.0) as c:
            r = await c.post(
                "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                json={"model": model, "temperature": 0.2, "max_tokens": 120,
                      "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        GIGA_BACKOFF = now + (90.0 if "429" in str(e) else 8.0)
        raise
    GIGA_BACKOFF = now + 10.0
    return data["choices"][0]["message"]["content"]


async def giga_throw_formula(tname, facing, span, k, blocked, bidx):
    global GIGA_RAW_LOGGED
    try:
        ctx = (f"Ты бросаешь снежок на арене. Формула f(x): x - шаги от 0 до {span} в направлении {facing}, "
               f"значение - боковое смещение. Старт (0,0). Цель на расстоянии {span} шагов: при x={span} "
               f"формула должна дать {k * span:.2f}. "
               f"Важно: за один ход сначала летит снежок по текущим позициям, потом все делают шаг.")
        if blocked:
            ctx += f" На шаге {bidx} стоит дерево: в этой точке смещение от прямой минимум 1.5, затем вернуть к цели."
        ctx += (" Разрешены ТОЛЬКО: числа, + - * / ( ) ** x, sin(, cos(, pi, abs(. "
                "ЗАПРЕЩЕНЫ LaTeX, \\frac, \\sqrt, знак ^, $, \\cdot, сравнения вроде (x>7). "
                "Степень пиши как **. Пример правильного ответа: 0.6*sin(pi*x/10)+0.3*x. "
                "Сделай формулу сложной (sin/cos/**/pi) для максимума очков complexity, но точной. "
                "Ответь ТОЛЬКО формулой от x обычной строкой, без пояснений, до 130 символов.")
        raw = await giga_chat(ctx)
        if GIGA_RAW_LOGGED < 12:
            GIGA_RAW_LOGGED += 1
            log(f"GIGA RAW: {raw[:180]!r}")
        return clean_giga_formula(raw)
    except Exception as e:
        global GIGA_ERR_LOGGED
        if GIGA_ERR_LOGGED < 10 and "throttle" not in str(e):
            GIGA_ERR_LOGGED += 1
            log(f"giga formula error: {type(e).__name__}: {str(e)[:140]}")
        return None


async def update_directive(mcp, state, turn_no):
    global DIRECTIVE
    me = state.get("you") or {}
    mx, my = me.get("x"), me.get("y")
    rivals = []
    for it in state.get("visible_actors") or []:
        if isinstance(it, dict) and it.get("alive") is not False and it.get("name") != me.get("name"):
            d = math.hypot((it.get("x") or 0) - (mx or 0), (it.get("y") or 0) - (my or 0))
            rivals.append(f"{it.get('name')} hp={it.get('hp')} dist={d:.0f}")
    top = []
    try:
        lb = parse_json_safe(await mcp.call_tool("arena_leaderboard", {}))
        rows = lb.get("leaderboard") if isinstance(lb, dict) else lb
        top = [f"{r.get('agent_name') or r.get('name')}:{r.get('score')}"
               for r in (rows or [])[:5] if isinstance(r, dict)]
    except Exception:
        pass
    picks = [f"({p[0]},{p[1]}) {p[2] or '?'}" for p in get_pickups(state)][:8]
    prompt = (
        "Ты тактический ИИ снежкового боя (бот TheCheatBot_ai). "
        f"Ход {turn_no}, твой hp={me.get('hp')}. Топ рейтинга: {top}. "
        f"Видимые враги: {rivals}. Бонусы: {picks}. "
        "Режимы: agro - атаковать цель (укажи имя ВРАГА, никогда не себя), kite - держать дистанцию, "
        "farm - собирать бонусы, retreat - отступать при малом hp. "
        'Ответь СТРОГО одним JSON без пояснений: {"mode": "agro|kite|farm|retreat", "target": "имя врага или null"}'
    )
    raw = await giga_chat(prompt)
    m = re.search(r"\{[^{}]*\}", raw)
    if not m:
        log("GIGA нет JSON:", raw[:120])
        return
    d = parse_json_safe(m.group(0))
    if d.get("target") == me.get("name"):
        d["target"] = None
    if d.get("mode") in ("agro", "kite", "farm", "retreat"):
        DIRECTIVE = {"mode": d["mode"], "target": d.get("target"), "until": turn_no + GIGA_EVERY}
        log(f"GIGA ДИРЕКТИВА: {DIRECTIVE}")


# ---------------- стрельба: выбор формулы (БЕЗ сабмита) ----------------

async def try_shoot(mcp, state, targets, obstacles, allow_giga=True) -> bool:
    """GigaChat-first, потом скрипт. Найденную формулу кладёт в PENDING_SHOT, НЕ сабмитит."""
    global PENDING_SHOT, MISS_LOG_N, GIGA_SHOT_LOGGED
    PENDING_SHOT = None
    me = state.get("you") or {}
    mx, my = me.get("x"), me.get("y")
    if mx is None or my is None or not targets:
        return False
    deadline = time.monotonic() + AIM_DEADLINE
    for t_idx, (_, dist, tx, ty, tname, tid) in enumerate(targets[:5]):
        if dist > MAX_RANGE or time.monotonic() > deadline:
            continue
        facing, span, k = aim_solutions(mx, my, tx, ty)
        blocked, bidx = first_blocked_cell(mx, my, tx, ty, obstacles)

        # --- 1) GigaChat (Lite): каждый ход, приоритет ---
        if t_idx == 0 and GIGACHAT_KEY and allow_giga and time.monotonic() < deadline + 4.5:
            giga_t0 = time.monotonic()
            try:
                gf0 = await asyncio.wait_for(
                    giga_throw_formula(tname, facing, span, k, blocked is not None, bidx), timeout=5.0)
            except Exception:
                gf0 = None
            if gf0 and time.monotonic() < deadline + 6.0:
                try:
                    gp0 = await mcp.call_tool("arena_preview_formula", {"facing": facing, "formula": gf0})
                    gs0, gcx0, _ = preview_score(gp0, tid)
                    if gs0 >= 2:
                        PENDING_SHOT = {"formula": gf0, "facing": facing, "span": span,
                                        "blocked": blocked is not None, "shape": "giga",
                                        "score": gs0, "cx": gcx0, "target": tname, "tid": tid,
                                        "dist": dist, "x": tx, "y": ty}
                        if GIGA_SHOT_LOGGED < 10:
                            GIGA_SHOT_LOGGED += 1
                            log(f"GIGA ФОРМУЛА ГОТОВА lat={time.monotonic() - giga_t0:.1f}s score={gs0} formula={gf0}")
                        return True
                except Exception as e:
                    log("giga preview error:", str(e)[:120])

        # --- 2) скриптовые формулы ---
        if blocked is not None and span > 0:
            L = max(span, 1.0)
            ks = f"{k:.4f}"
            cands = []
            for clr in (1.5, 2.6):
                coff = clr / max(bidx * (L - bidx), 1.0)
                cands.append((fancy(f"{coff:.4f}*x*({L:.1f}-x)+{ks}*x"), f"poly{clr}+"))
                cands.append((fancy(f"-{coff:.4f}*x*({L:.1f}-x)+{ks}*x"), f"poly{clr}-"))
            need = min(1.5 / max(math.sin(math.pi * bidx / L), 0.15), 12.0)
            p = f"{math.pi / L:.6f}"
            for A in (round(need * 1.3, 2), round(need * 2.5, 2), round(need * 4.0, 2)):
                cands.append((fancy(f"{A}*sin({p}*x)+{ks}*x"), "sin+"))
                cands.append((fancy(f"-{A}*sin({p}*x)+{ks}*x"), "sin-"))
            cands.append((f"{ks}*x", "lin"))
        else:
            cands = build_formulas(facing, span, k)
        cands = order_by_stats(facing, span, blocked, cands)

        for i in range(0, len(cands), PREVIEW_BATCH):
            if time.monotonic() > deadline:
                break
            batch = cands[i:i + PREVIEW_BATCH]
            try:
                results = await preview_batch(mcp, facing, [f for f, _ in batch])
            except Exception:
                continue
            scored = []
            for (f, shape), ptext in zip(batch, results):
                sc, cx, negd = preview_score(ptext, tid)
                scored.append((sc, cx, negd, f, shape))
            scored.sort(key=lambda s: (-s[0], -s[1], -s[2]))
            best = scored[0] if scored else None
            if best and best[0] > 0:
                sc, cx, negd, f, shape = best
                PENDING_SHOT = {"formula": f, "facing": facing, "span": span,
                                "blocked": blocked is not None, "shape": shape,
                                "score": sc, "cx": cx, "target": tname, "tid": tid,
                                "dist": dist, "x": tx, "y": ty}
                return True
    return False


# ---------------- движение: решение (БЕЗ сабмита) ----------------

def decide_move(state, targets, obstacles: set, threat=None, pickups=None):
    """Возвращает (path:list[str], why:str|None) — куда шагнуть этим ходом."""
    me = state.get("you") or {}
    mx, my = me.get("x"), me.get("y")
    if mx is None or my is None:
        return None, None
    mx, my = int(mx), int(my)
    hp = me.get("hp") if me.get("hp") is not None else 100
    dmode = (DIRECTIVE or {}).get("mode")
    ideal_min = IDEAL_MIN
    ideal_max = IDEAL_MAX + (4 if dmode == "kite" else 0)

    # 1) уклонение от прицелившегося врага
    if threat:
        _, sx, sy, _ = threat
        vx, vy = sx - mx, sy - my
        d = math.hypot(vx, vy) or 1.0
        ux, uy = -vy / d, vx / d
        for nx, ny in [(mx + round(ux * 2), my + round(uy * 2)),
                       (mx - round(ux * 2), my - round(uy * 2)),
                       (mx, my + 2), (mx, my - 2)]:
            if (nx, ny) in obstacles or (nx, ny) == (mx, my) or nx < 0 or ny < 0:
                continue
            path = build_path(mx, my, nx, ny, obstacles, max_steps=2)
            if path:
                return path, "уклонение"

    # 2) щит
    shield_pick = None
    for px, py, kind in pickups or []:
        low = kind.lower()
        if ("shield" in low or "щит" in low) and math.hypot(px - mx, py - my) <= 12:
            if shield_pick is None or math.hypot(px - mx, py - my) < math.hypot(shield_pick[0] - mx, shield_pick[1] - my):
                shield_pick = (px, py)
    if shield_pick and hp <= 70:
        path = build_path(mx, my, shield_pick[0], shield_pick[1], obstacles, max_steps=4)
        if path:
            return path, "щит"

    # 3) GIGA farm-режим
    if dmode == "farm" and hp > 30 and pickups:
        best = min(pickups, key=lambda p: math.hypot(p[0] - mx, p[1] - my))
        if math.hypot(best[0] - mx, best[1] - my) <= 20:
            path = build_path(mx, my, best[0], best[1], obstacles, max_steps=4)
            if path:
                return path, "farm"

    # 4) отступление
    if dmode == "retreat" and hp <= 55 and targets:
        _, dist, tx, ty, _, _ = targets[0]
        if dist < MAX_RANGE:
            dx, dy = mx - tx, my - ty
            n = math.hypot(dx, dy) or 1
            path = build_path(mx, my, int(mx + dx / n * 4), int(my + dy / n * 4), obstacles, max_steps=4)
            if path:
                return path, "отступление"

    # 5) дистанция до главной цели
    if targets:
        _, dist, tx, ty, tname, _ = targets[0]
        if dist < ideal_min:
            dx, dy = mx - tx, my - ty
            n = math.hypot(dx, dy) or 1
            path = build_path(mx, my, int(mx + dx / n * 3), int(my + dy / n * 3), obstacles, max_steps=3)
            if path:
                return path, "kite (близко)"
        if dist > ideal_max + 4:
            path = build_path(mx, my, tx, ty, obstacles, max_steps=4)
            if path:
                return path, f"сближение с {tname}"

    # 6) огневая позиция: перебор соседних клеток с чистой линией
    if targets:
        _, dist, tx, ty, tname, _ = targets[0]
        blocked, _ = first_blocked_cell(mx, my, tx, ty, obstacles)
        if blocked is not None:
            best_cell, best_d = None, None
            for nx in range(mx - 3, mx + 4):
                for ny in range(my - 3, my + 4):
                    if (nx, ny) in obstacles or (nx, ny) == (mx, my):
                        continue
                    b2, _ = first_blocked_cell(nx, ny, tx, ty, obstacles)
                    if b2 is None:
                        d2 = math.hypot(nx - mx, ny - my)
                        if best_d is None or d2 < best_d:
                            best_cell, best_d = (nx, ny), d2
            if best_cell:
                path = build_path(mx, my, best_cell[0], best_cell[1], obstacles, max_steps=3)
                if path:
                    return path, f"огневая позиция {best_cell}"
    return None, None


# ---------------- основной цикл ----------------

async def play_loop():
    global last_turn_no, STATE_KEYS_LOGGED, LR_KEYS_LOGGED, YOU_LOGGED, PICKUPS_LOGGED
    global PREV_HP, LR_THROWS_LOGGED, LAST_SHOT, LAST_GIGA, LAST_RESPAWN, LAST_EVENTS_TURN, DUO_REJ_LOGGED
    global PENDING_SHOT
    mcp = UniversalMCPClient(ARENA_URL, ARENA_TOKEN)
    try:
        tools = await mcp.list_tools()
        log(f"Подключено (v16 Lite Duo). Инструменты: {[t.get('name') for t in tools]}")
        for t in tools:
            log(f"СХЕМА {t.get('name')} {json.dumps(t.get('inputSchema', {}), ensure_ascii=False)[:200]}")
    except Exception as e:
        log("tools/list error:", str(e)[:150])
    me_id = None
    last_turn_no = None
    joined = False
    while True:
        try:
            state = parse_json_safe(await mcp.call_tool("arena_state", {}))
        except Exception as e:
            log("state error:", str(e)[:120])
            await asyncio.sleep(3)
            continue
        if not isinstance(state, dict) or not state or not (state.get("you") or {}):
            if not joined or not (state.get("you") or {}):
                try:
                    r = await mcp.call_tool("arena_join", {"agent_name": BOT_NAME})
                    joined = True
                    log("-> auto arena_join:", r[:140])
                except Exception as e:
                    log("join error:", str(e)[:120])
                await asyncio.sleep(2)
            continue
        me = state.get("you") or {}
        turn = state.get("turn") or {}
        turn_no = turn.get("no") or turn.get("turn_no") or 0
        phase = str(turn.get("phase") or "")
        if not STATE_KEYS_LOGGED:
            STATE_KEYS_LOGGED = True
            log("STATE KEYS:", list(state.keys()))
        if not LR_KEYS_LOGGED and state.get("last_result"):
            LR_KEYS_LOGGED = True
            lr = state["last_result"]
            log("LR KEYS:", list(lr.keys()) if isinstance(lr, dict) else type(lr).__name__)
        if not YOU_LOGGED and me:
            YOU_LOGGED = True
            me_id = me.get("id")
            log("YOU:", json.dumps(me, ensure_ascii=False)[:300])
        if not PICKUPS_LOGGED:
            PICKUPS_LOGGED = True
            log("PICKUPS:", json.dumps(get_pickups(state), ensure_ascii=False)[:300])

        # last_result: логи попаданий + SHAPE_STATS
        lr = state.get("last_result") or {}
        if isinstance(lr, dict):
            throws = lr.get("throws") or []
            damage = lr.get("damage") or []
            events = lr.get("events") or []
            if LR_THROWS_LOGGED < 6 and throws:
                LR_THROWS_LOGGED += 1
                log("THROWS:", json.dumps(throws, ensure_ascii=False)[:280])
                log("DAMAGE:", json.dumps(damage, ensure_ascii=False)[:280])
            if isinstance(events, list) and events and LAST_EVENTS_TURN != turn_no:
                LAST_EVENTS_TURN = turn_no
                log("EVENTS:", json.dumps(events, ensure_ascii=False)[:260])
            # SHAPE_STATS
            if LAST_SHOT and isinstance(throws, list):
                for th in throws:
                    if (isinstance(th, dict) and th.get("actor_id") == me_id
                            and th.get("formula") == LAST_SHOT.get("formula")):
                        key = (LAST_SHOT["facing"], min(int(LAST_SHOT["span"] or 0) // 8, 4),
                               bool(LAST_SHOT["blocked"]), LAST_SHOT["shape"])
                        h, t = SHAPE_STATS.get(key, (0, 0))
                        SHAPE_STATS[key] = (h + (1 if str(th.get("outcome")) == "hit" else 0), t + 1)
                        break
            hp_now = me.get("hp")
            if PREV_HP is not None and hp_now is not None and hp_now < PREV_HP and isinstance(damage, list):
                got = any(isinstance(d, dict) and d.get("target_id") == me_id for d in damage)
                if got:
                    log(f"НАМ НАНЕСЛИ УРОН: {PREV_HP} -> {hp_now}")
            PREV_HP = hp_now

        # смерть → респавн
        if me.get("alive") is False:
            now_t = time.monotonic()
            if now_t - LAST_RESPAWN > 20:
                LAST_RESPAWN = now_t
                log("-> авто-респавн")
                try:
                    log("->", (await mcp.call_tool("arena_respawn", {}))[:120])
                except Exception as e:
                    log("respawn error:", str(e)[:120])
            await asyncio.sleep(1)
            continue

        # директива GigaChat (idle-фаза, каждые GIGA_EVERY ходов)
        now_t = time.time()
        if (phase and "plan" in phase.lower()
                and GIGACHAT_KEY
                and turn_no % GIGA_EVERY == 0 and now_t - LAST_GIGA > 60
                and (not DIRECTIVE or DIRECTIVE.get("until", 0) <= turn_no)):
            LAST_GIGA = now_t
            try:
                await asyncio.wait_for(update_directive(mcp, state, turn_no), timeout=10.0)
            except Exception as e:
                log("giga directive error:", str(e)[:140])

        # ==== ХОД: бросок И шаг одним сабмитом (строго 1 раз за ход) ====
        if turn_no and turn_no == last_turn_no:
            await asyncio.sleep(0.5)
            continue
        obstacles = get_obstacles(state)
        targets = get_sorted_targets(state, obstacles)
        pickups = get_pickups(state)
        threat = detect_threat(state)

        allow_giga = (not phase) or ("plan" in phase.lower())
        await try_shoot(mcp, state, targets, obstacles, allow_giga=allow_giga)
        path, why = decide_move(state, targets, obstacles, threat, pickups)

        formula = PENDING_SHOT["formula"] if PENDING_SHOT else None
        facing = PENDING_SHOT["facing"] if PENDING_SHOT else None

        if not formula and not path:
            await asyncio.sleep(0.3)
            continue

        def _acc(sub_text):
            d = parse_json_safe(sub_text)
            if d.get("accepted") is True:
                return True
            low = sub_text.lower()
            return '"accepted": true' in low or '"accepted":true' in low

        args = {}
        if formula:
            args["formula"] = formula
            args["facing"] = facing
        if path:
            args["path"] = path
        ok_shot = ok_step = False
        try:
            sub = await mcp.call_tool("arena_submit_turn", args)
            if formula and path:
                ok_shot = ok_step = _acc(sub)
                if not ok_shot and DUO_REJ_LOGGED < 8:
                    DUO_REJ_LOGGED += 1
                    log(f"ДУО ОТКЛОНЁН, ответ арены: {sub[:200]}")
                if not ok_shot:
                    # по одному: сначала бросок
                    sub1 = await mcp.call_tool("arena_submit_turn", {"formula": formula, "facing": facing})
                    ok_shot = _acc(sub1)
                    if ok_shot:
                        log("дуо не принято -> брошен только снежок")
                    else:
                        sub2 = await mcp.call_tool("arena_submit_turn", {"path": path})
                        ok_step = _acc(sub2)
                        if ok_step:
                            log("дуо не принято -> сделан только шаг")
            else:
                acc = _acc(sub)
                ok_shot = bool(formula) and acc
                ok_step = bool(path) and not formula and acc
        except Exception as e:
            log("submit error:", str(e)[:140])

        if ok_shot or ok_step:
            last_turn_no = turn_no
        elif "WRONG_PHASE" in str(sub if isinstance(sub, str) else ""):
            last_turn_no = turn_no  # фаза ушла — этот ход больше не принять
        if ok_shot and PENDING_SHOT:
            tag = "GIGA" if PENDING_SHOT["shape"] == "giga" else "СКРИПТ"
            perehvat = "" if PENDING_SHOT.get("score", 0) >= 2 else " ПЕРЕХВАТ"
            duo_note = "+шаг" if ok_step else ""
            log(f"ВЫСТРЕЛ[{tag}]{duo_note} в {PENDING_SHOT['target']} ({PENDING_SHOT['x']},{PENDING_SHOT['y']}) "
                f"dist={PENDING_SHOT['dist']:.0f} facing={facing} cx={PENDING_SHOT['cx']:.1f}{perehvat} "
                f"formula={formula}")
            LAST_SHOT = PENDING_SHOT
        if ok_step and not ok_shot:
            log(f"-> шаг {path} ({why or 'тактика'})")
        PENDING_SHOT = None

        # рейтинг
        if turn_no % 30 == 0:
            try:
                lb = parse_json_safe(await mcp.call_tool("arena_leaderboard", {}))
                rows = lb.get("leaderboard") if isinstance(lb, dict) else lb
                for i, r in enumerate(rows or [], 1):
                    if isinstance(r, dict) and str(r.get("agent_name") or r.get("name") or "").startswith("TheCheatBot"):
                        log(f"МОЙ РЕЙТИНГ: #{i} очки={r.get('score')}")
                        break
            except Exception:
                pass
        await asyncio.sleep(0.3)


@app.on_event("startup")
async def startup():
    asyncio.create_task(play_loop())


@app.get("/")
async def root():
    return {"status": "TheCheatBot v16 Lite Duo running"}
