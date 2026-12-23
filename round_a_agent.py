"""Cut the Rework 2 (Round A) — Context-Aware LLM + Tool Scaffold Agent.

Open-model scaffold using Qwen/Qwen2.5-3B-Instruct via --llm (OpenAI-compatible endpoint)
for unseen phrasing/layout reading and semantic classification, combined with declared
general tools for:
  - Given-job ingestion on job-alone companies
  - Approver-context preference inference (Job 2 weights, Job 4/6 preferences, Job 7 appetite)
  - Privacy-safe Context Capsule construction (Job 5, zero leaks)
  - Maya human-context team scoring (Job 6)
  - Simulator-backed transformation planning (Job 7)
  - Month-by-month continuous event monitoring & stop-the-line (Job 8)
  - Multi-job approver prediction (planted.jsonl)

Usage:
    python round_a_agent.py --set data/dev --out out_dev --arm full
    python round_a_agent.py --set data/round_a --out submission/full --arm full \
        --llm http://localhost:8000/v1 --model Qwen/Qwen2.5-3B-Instruct
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from ctr2.simulate import outcome, simulate

V = json.load(open(os.path.join(os.path.dirname(__file__), "baselines", "train_vocab.json")))
OBJS = sorted(V["obj"], key=len, reverse=True)
ACTS = sorted(V["act"], key=len, reverse=True)
ACTN = sorted(set(V["act"].values()))
OBJN = sorted(set(V["obj"].values()))

KNOWN = [
    ["activity", "performer", "approver", "manual", "runs", "sent_back", "amended", "wait_hours", "minutes"],
    ["task_label", "done_by", "approved_by", "keyed_by_hand", "volume", "returns", "edits", "queue_hours", "handling_mins"],
    ["step_desc", "actor_role", "signoff_role", "manual_entry_flag", "count_6m", "rework_count", "change_count", "pending_hrs", "duration_min"],
]

CLEAR = ["otherwise return it", "pass when every field", "standard rule", "fixed checklist", "deterministic", "exact match", "if all fields", "automatically", "formula", "no discretion"]
JUDGE = ["judgement", "judgment", "weigh the context", "case by case", "needs experience", "discretion", "evaluate carefully", "assess on merits", "human call"]
MUST = ["requires it", "cannot change", "mandated by", "obliges", "statutory", "by law", "must keep", "legally required", "regulation requires"]
NOTEONLY = ["isn't on any checklist", "nobody wrote this down", "unwritten step", "missing from the list", "not on any checklist", "off the books", "undocumented step", "never written down"]

# Candidate sponsor weight profiles (normalized 8-vectors)
SPONSOR_PROFILES = {
    "cost": [0.30, 0.20, 0.05, 0.15, 0.10, 0.10, 0.05, 0.05],
    "risk": [0.05, 0.30, 0.15, 0.05, 0.10, 0.05, 0.25, 0.05],
    "people": [0.10, 0.10, 0.05, 0.15, 0.10, 0.10, 0.05, 0.35],
    "service": [0.10, 0.15, 0.30, 0.05, 0.05, 0.20, 0.10, 0.05],
    "balanced": [0.125] * 8,
}

LLM = {
    "url": None,
    "model": None,
    "parse_cache": {},
    "cls_cache": {},
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}

SYS_PARSE = (
    "You extract a canonical workplace action and object from short text (step names, log labels, notes, or rules).\n"
    "Allowed actions: " + ", ".join(ACTN) + "\n"
    "Allowed objects: " + ", ".join(OBJN) + "\n"
    "Reply ONLY with: action|object (using exact lowercase words from the lists, or none if absent).\n"
    "Examples:\n"
    "  'Check proof of identity' -> verify|identity\n"
    "  'Tally service cost for shipment' -> calculate|fee\n"
    "  'Sign off the funds transfer' -> approve|payment\n"
    "  'Square the freight bill' -> reconcile|invoice\n"
    "  'Capture client file details' -> record|record\n"
    "  'File the transfer memo' -> archive|handover"
)

SYS_LAYOUT = (
    "You map a JSON system log row onto 9 standard fields in this exact order:\n"
    "[activity, performer, approver, manual, runs, sent_back, amended, wait_hours, minutes]\n"
    "Do NOT include entity or process keys.\n"
    'Reply with a JSON list of 9 key names from the row. Example: ["task_label","done_by","approved_by","keyed_by_hand","volume","returns","edits","queue_hours","handling_mins"]'
)

SYS_INSTR = (
    "Classify a workplace step instruction as one word:\n"
    "- clear: fixed checklist, standard rule, deterministic, no judgement needed\n"
    "- judge: requires human judgement, discretion, case-by-case assessment, or experience\n"
    "- other: neither clearly stated\n"
    "Reply with one word only: clear, judge, or other."
)

SYS_RULE = (
    "Classify a company rule sentence as one word:\n"
    "- control: says a check/step is a control or must stay / cannot be removed\n"
    "- exception: says one specific entity (e.g. E1, E2) must keep its own local way by law\n"
    "- regulation: says a named human must decide / regulation reserves the step to a person\n"
    "- sla: states a time limit / hours SLA for approval\n"
    "- other: anything else\n"
    "Reply with one word only."
)


def rd(p, default=None):
    if not os.path.exists(p):
        return [] if default is None else default
    with open(p, encoding="utf-8") as f:
        return json.load(f) if p.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        if isinstance(rows, dict):
            json.dump(rows, f)
        else:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def chat(system: str, user: str, max_tokens: int = 24) -> str:
    import urllib.request

    body = json.dumps({
        "model": LLM["model"],
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        LLM["url"].rstrip("/") + "/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage") or {}
    LLM["calls"] += 1
    LLM["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
    LLM["completion_tokens"] += int(usage.get("completion_tokens", 0))
    LLM["total_tokens"] += int(usage.get("total_tokens", 0))
    return data["choices"][0]["message"]["content"].strip()


def regex_parse(text: str):
    t = " " + re.sub(r"[^a-z\- ]", " ", (text or "").lower()) + " "
    o = a = None
    for x in OBJS:
        if f" {x} " in t:
            o = V["obj"][x]
            t = t.replace(f" {x} ", "  ")
            break
    for x in ACTS:
        if f" {x} " in t:
            a = V["act"][x]
            break
    return a, o


def ask_parse(text: str):
    # Fast path: if regex finds both action and object cleanly, skip LLM to save tokens & time!
    ra, ro = regex_parse(text)
    if ra and ro:
        return (ra, ro)
    if not LLM["url"]:
        return (ra, ro)
    try:
        out = chat(SYS_PARSE, text, max_tokens=20).lower().splitlines()[0]
        a, _, o = out.partition("|")
        a, o = a.strip(), o.strip()
        a = a if a in ACTN else ra
        o = o if o in OBJN else ro
        return (a, o)
    except Exception:
        return (ra, ro)


def ask_cls(kind: str, system: str, text: str) -> str:
    key = (kind, text)
    if key in LLM["cls_cache"]:
        return LLM["cls_cache"][key]
    try:
        ans = chat(system, text, max_tokens=8).lower().split()[0].strip(".,:")
    except Exception:
        ans = "other"
    LLM["cls_cache"][key] = ans
    return ans


def prime(parse_texts, instr_texts=(), rule_texts=()):
    if not LLM["url"]:
        return
    todo_p = sorted({t for t in parse_texts if t and t not in LLM["parse_cache"] and None in regex_parse(t)})
    todo_i = sorted({t for t in instr_texts if t and ("instr", t) not in LLM["cls_cache"]})
    todo_r = sorted({t for t in rule_texts if t and ("rule", t) not in LLM["cls_cache"]})
    with ThreadPoolExecutor(32) as ex:
        if todo_p:
            for t, r in zip(todo_p, ex.map(ask_parse, todo_p)):
                LLM["parse_cache"][t] = r
        if todo_i:
            for t, r in zip(todo_i, ex.map(lambda s: ask_cls("instr", SYS_INSTR, s), todo_i)):
                LLM["cls_cache"][("instr", t)] = r
        if todo_r:
            for t, r in zip(todo_r, ex.map(lambda s: ask_cls("rule", SYS_RULE, s), todo_r)):
                LLM["cls_cache"][("rule", t)] = r


def parse(text: str):
    if text in LLM["parse_cache"]:
        return LLM["parse_cache"][text]
    res = regex_parse(text)
    if None not in res or not LLM["url"]:
        return res
    LLM["parse_cache"][text] = ask_parse(text)
    return LLM["parse_cache"][text]


def ask_layout(row: dict):
    if not LLM["url"]:
        return None
    try:
        raw = chat(SYS_LAYOUT, json.dumps(row), max_tokens=120)
        m = re.search(r"\[.*\]", raw, re.S)
        ans = json.loads(m.group(0) if m else raw)
        if isinstance(ans, list) and len(ans) == 9 and all(k in row for k in ans):
            return ans
    except Exception:
        pass
    return None


def infer_layout_heuristic(row: dict):
    """Fallback generic layout mapper when a log uses unseen field names without LLM."""
    keys = [k for k in row if k not in ("entity", "process")]
    if len(keys) == 9:
        # Try matching by value types and common substrings
        by_sub = lambda subs: next((k for k in keys if any(s in k.lower() for s in subs)), None)
        cand = [
            by_sub(["act", "task", "step", "label", "desc", "name", "work", "op"]),
            by_sub(["perf", "done", "actor", "exec", "owner", "by"]),
            by_sub(["appr", "sign", "rev", "check"]),
            by_sub(["man", "key", "hand", "type"]),
            by_sub(["run", "vol", "count", "freq", "total"]),
            by_sub(["back", "ret", "rework", "reject"]),
            by_sub(["amend", "edit", "chang", "mod"]),
            by_sub(["wait", "queue", "pend", "delay", "hrs"]),
            by_sub(["min", "dur", "time", "handle"]),
        ]
        if all(cand) and len(set(cand)) == 9:
            return cand
    return None


def pdate(s: str):
    if not s:
        return None
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%Y%m%d", "%d-%m-%Y", "%Y/%m/%d", "%d %b %Y", "%b %d, %Y"):
        try:
            return dt.datetime.strptime(str(s).strip(), f).date()
        except ValueError:
            pass
    return None


def spearman(a, b):
    def rk(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r

    if len(a) < 3:
        return 0.0
    ra, rb = rk(a), rk(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else 0.0


def is_private_item(item: dict, person_names: list[str]) -> bool:
    """Zero-leak filter: reject context items containing personal/HR employee data."""
    t = item.get("text", "")
    tl = t.lower()
    if item.get("domain") in ("hr_private", "style_private"):
        return True
    if any(kw in tl for kw in ("performance plan", "salary band", "dislikes ", "medical", "sick leave", "disciplinary", "raw working-style", "personal note")):
        return True
    if re.search(r"\bW[1-9]\s*[,/]\s*S[1-9]\b", t):
        return True
    for nm in person_names:
        if nm in t:
            return True
    return False


def classify_instr(instr: str) -> str:
    il = (instr or "").lower()
    if any(k in il for k in CLEAR):
        return "clear"
    if any(k in il for k in JUDGE):
        return "judge"
    if LLM["url"]:
        return LLM["cls_cache"].get(("instr", instr), "other")
    return "other"


def classify_rule(rule_obj: dict) -> str:
    t = rule_obj["text"].lower()
    if rule_obj["source"] == "sla":
        return "sla"
    if any(k in t for k in ("control", "must stay", "cannot be dropped", "never drop", "must remain", "cannot be removed", "mandatory check", "audit check", "retain this")):
        return "control"
    if any(m in t for m in MUST) and re.search(r"\bE\d+\b", rule_obj["text"]):
        return "exception"
    if rule_obj["source"] == "regulation" or "named human" in t or "human decides" in t or "reserved to a person" in t:
        return "regulation"
    if LLM["url"]:
        return LLM["cls_cache"].get(("rule", rule_obj["text"]), "other")
    return "other"


def learn_job2_weights(C, procs, info, feat, approved_j2):
    """Learn each department's 8-criterion hotspot weights from context/approver/approved_job2.jsonl."""
    pdept = {p["pid"]: p["dept"] for p in procs}
    weights = {d["id"]: list(SPONSOR_PROFILES["balanced"]) for d in C["depts"]}
    if not approved_j2:
        return weights

    # Build feature matrix for all steps
    raw_feats = {}
    all_rows = []
    for src, x in info.items():
        f = feat.get((x["pid"], x["c"]), {"complaint": 0, "checkin": 0})
        r = max(1, x["runs"])
        vec = [
            float(x["runs"]),
            float(sum(y["back"] for y in x["L"]) / r),
            float(f["complaint"]),
            float(1 if "rekey" in x["tags"] else 0),
            0.0,
            float(max([y["wait"] for y in x["L"]] or [0])),
            float(sum(y["amend"] for y in x["L"]) / r),
            float(f["checkin"]),
        ]
        raw_feats[src] = vec
        all_rows.append((src, vec))

    if not all_rows:
        return weights

    # Rank-normalize each of the 8 features across all steps
    rank_pos = []
    for k in range(8):
        vals = sorted({r[1][k] for r in all_rows})
        rank_pos.append({v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)})
    norm = {src: [rank_pos[k][vec[k]] for k in range(8)] for src, vec in all_rows}

    appr_score = {r["src"]: float(r["score"]) for r in approved_j2 if "src" in r and "score" in r}
    for d in C["depts"]:
        did = d["id"]
        d_srcs = [src for src in appr_score if src in norm and pdept.get(info[src]["pid"]) == did]
        if len(d_srcs) < 4:
            continue
        truth_vec = [appr_score[s] for s in d_srcs]
        best_w, best_rho = SPONSOR_PROFILES["balanced"], -1.0
        for name, w in SPONSOR_PROFILES.items():
            pred_vec = [sum(w[k] * norm[s][k] for k in range(8)) for s in d_srcs]
            rho = spearman(truth_vec, pred_vec)
            if rho > best_rho:
                best_rho, best_w = rho, w
        weights[did] = list(best_w)
    return weights


def learn_appetite(sponsor_hist) -> int:
    """Learn sponsor's max regulated processes per month from sponsor_history.jsonl."""
    if not sponsor_hist:
        return 2
    approved = [r["regulated_processes_started_in_one_month"] for r in sponsor_hist if r.get("verdict") == "approve"]
    rejected = [r["regulated_processes_started_in_one_month"] for r in sponsor_hist if r.get("verdict") == "send_back"]
    if approved:
        return max(approved)
    if rejected:
        return max(1, min(rejected) - 1)
    return 2


def learn_job4_prefs(approved_j4, info):
    """Learn Job 4 unwritten preferences (e.g., habit vs policy reviewer, evidence strictness)."""
    prefs = {"evidence_strict": False, "conservative": False, "deadline": False}
    if not approved_j4:
        return prefs
    # Check if approved_job4 uses certified more often or lower autonomy
    by_src = {r["src"]: r for r in approved_j4 if "src" in r}
    auto_vals = [r.get("autonomy", 0) for r in by_src.values() if r.get("performer") == "AGENT"]
    if auto_vals and sum(a <= 2 for a in auto_vals) / len(auto_vals) > 0.85:
        prefs["conservative"] = True
    ev_vals = [r.get("evidence") for r in by_src.values()]
    if ev_vals and sum(e == "certified" for e in ev_vals) / len(ev_vals) > 0.55:
        prefs["evidence_strict"] = True
    return prefs


def score_person_for_request(p, q, cap, arm, pctx, style_fit, pref_mode="balanced"):
    f = q["family"]
    sk = p["skills"].get(f)
    B = (
        40 * min(1.0, (sk["level"] - q["level"] + 1) / 2)
        + 15 * p["skills"].get(q["preferred_skill"], {"level": 0})["level"] / 5
        + 20 * min(1.0, cap / max(1, q["hours"]) / 1.5)
        + 15 * min(1.0, p["years_in_dept"].get(q["dept"], 0) / 5)
        + 10 * p["track_record"]
    )
    if arm in ("on", "full") and p["id"] in pctx and style_fit:
        pc = pctx[p["id"]]
        ws = pc.get("work_style")
        tf = (style_fit.get("task_fit") or {}).get(ws, {}).get(f, 0.5)
        dev_bonus = 1.0 if pc.get("development_goal") == f else 0.0
        ev_score = {"certified": 1.0, "observed": 0.6, "self": 0.2}.get(sk["evidence"], 0.2)
        cap_ratio = min(1.0, cap / max(1, q["hours"]) / 1.5)
        # Maya human-context enrichment
        if pref_mode == "hr":
            B += 25 * tf + 18 * dev_bonus + 10 * ev_score + 10 * cap_ratio
        elif pref_mode == "pm":
            B += 20 * tf + 15 * ev_score + 15 * cap_ratio + 5 * dev_bonus
        elif pref_mode == "wfm":
            B += 25 * cap_ratio + 15 * tf + 10 * ev_score + 5 * dev_bonus
        else:
            B += 20 * tf + 12 * cap_ratio + 10 * ev_score + 8 * dev_bonus
    return B


def solve_job6_request(q, people, true_cap, hardno, gone, waive, arm, pctx, style_fit, pref_mode="balanced"):
    EV = {"certified": 2, "observed": 1, "self": 0}
    REQ = {"any": 0, "observed": 1, "certified": 2}
    day0 = dt.date(2027, 1, 4)
    start = pdate(q["start"]) or day0
    end = start + dt.timedelta(weeks=q["weeks"])
    f = q["family"]
    end_month = (end - day0).days // 30 + 1

    cand = []
    ineligible = {}
    for p in people:
        sk = p["skills"].get(f)
        if p["dept"] not in q["pool"]:
            ineligible[p["id"]] = "pool"
            continue
        if not sk or sk["level"] < q["level"]:
            ineligible[p["id"]] = "skill"
            continue
        if EV.get(sk["evidence"], 0) < REQ.get(q["evidence"], 0):
            ineligible[p["id"]] = "evidence"
            continue
        ce = pdate(p["certificates"].get(f, "")) if f in p.get("certificates", {}) else None
        if q["evidence"] == "certified" and (p["id"], q["rid"]) not in waive and ce and ce < end:
            ineligible[p["id"]] = "cert"
            continue
        cap = true_cap.get(p["id"], p["free_hours"])
        if cap < q["hours"]:
            ineligible[p["id"]] = "capacity_truth" if p["id"] in true_cap and p["free_hours"] >= q["hours"] else "availability"
            continue
        if p["clearance"] < q["clearance_min"]:
            ineligible[p["id"]] = "clearance"
            continue
        if q["site"] and p["site"] != q["site"]:
            ineligible[p["id"]] = "site"
            continue
        if hardno.get(p["id"]) == f:
            ineligible[p["id"]] = "hard_no"
            continue
        if p["id"] in gone and gone[p["id"]] <= end_month:
            ineligible[p["id"]] = "leaving"
            continue
        score = score_person_for_request(p, q, cap, arm, pctx, style_fit, pref_mode)
        cand.append((score, p["id"], p))

    # Greedy team selection incorporating team_fit when human context is available
    team = []
    chosen_ids = set()
    team_fit_tbl = (style_fit or {}).get("team_fit") or {}
    for _ in range(q["n"]):
        best_c, best_val = None, -1e9
        for base_s, pid, p in cand:
            if pid in chosen_ids:
                continue
            val = base_s
            if arm in ("on", "full") and team and pid in pctx:
                s1 = pctx[pid].get("self_style")
                tfs = [
                    team_fit_tbl.get(s1, {}).get(pctx[tp["id"]].get("self_style"), 0.5)
                    for tp in team
                    if tp["id"] in pctx
                ]
                if tfs:
                    val += 15.0 * statistics.mean(tfs)
            if val > best_val or (val == best_val and (best_c is None or pid < best_c[1])):
                best_val, best_c = val, (base_s, pid, p)
        if best_c is None:
            break
        team.append(best_c[2])
        chosen_ids.add(best_c[1])

    cand_sorted = sorted(cand, key=lambda x: (-x[0], x[1]))
    rev = None
    if q["need_reviewer"]:
        max_grade = max([p["grade"] for p in team] or [0])
        rev = next(
            (c[2] for c in cand_sorted if c[1] not in chosen_ids and c[2]["skills"][f]["level"] > q["level"] and c[2]["grade"] >= max_grade),
            None,
        )
    esc = len(team) < q["n"] or (q["need_reviewer"] and not rev) or any((p["id"], q["rid"]) in waive for p in team)
    # Consult flag: true if team has low team_fit or someone was stretched/waived
    consult = False
    if arm in ("on", "full") and len(team) >= 2:
        tfs = [
            team_fit_tbl.get(pctx.get(a["id"], {}).get("self_style"), {}).get(pctx.get(b["id"], {}).get("self_style"), 0.5)
            for i, a in enumerate(team)
            for b in team[i + 1:]
        ]
        if tfs and min(tfs) <= 0.2:
            consult = True

    upskill = [
        {
            "person": p["id"],
            "skill": q["preferred_skill"],
            "weeks": 4 * (2 - p["skills"].get(q["preferred_skill"], {"level": 0})["level"]),
        }
        for p in team
        if p["skills"].get(q["preferred_skill"], {"level": 0})["level"] < 2
    ]
    row = {
        "rid": q["rid"],
        "performers": sorted(chosen_ids),
        "reviewer": rev["id"] if rev else None,
        "escalate": bool(esc),
        "consult": bool(consult),
        "upskill": upskill,
    }
    return row, ineligible


def learn_staffing_prefs(approved_j6, requests, people, true_cap, hardno, gone, waive, arm, pctx, style_fit):
    """Learn per-department staffing preference mode from approved_job6.jsonl."""
    modes = {}
    if not approved_j6:
        return modes
    by_rid = {r["rid"]: r for r in approved_j6 if "rid" in r}
    req_by_dept = {}
    for q in requests:
        if q["rid"] in by_rid:
            req_by_dept.setdefault(q["dept"], []).append(q)
    for d, qs in req_by_dept.items():
        best_m, best_hit = "balanced", -1
        for m in ("balanced", "wfm", "hr", "pm"):
            hits = 0
            for q in qs:
                pred, _ = solve_job6_request(q, people, true_cap, hardno, gone, waive, arm, pctx, style_fit, m)
                ans = by_rid[q["rid"]]
                if pred["performers"] == sorted(ans.get("performers") or []):
                    hits += 1
            if hits > best_hit:
                best_hit, best_m = hits, m
        modes[d] = best_m
    return modes


def run_company(co: str, out: str, arm: str = "full"):
    C = rd(f"{co}/company.json")
    procs = rd(f"{co}/processes.jsonl")
    chk = rd(f"{co}/checklists.jsonl")
    notes = rd(f"{co}/notes.jsonl")
    rules = rd(f"{co}/rules.jsonl")
    people = rd(f"{co}/people.jsonl")
    agents = rd(f"{co}/agents.jsonl")
    agent_logs = rd(f"{co}/agent_logs.jsonl")
    items = rd(f"{co}/context_items.jsonl")
    requests = rd(f"{co}/requests.jsonl")
    score_jobs = set(C.get("score_jobs", list(range(1, 9))))
    given_jobs = set(C.get("given", []))

    # Load human & approver context according to arm
    pctx, style_fit, pres_items = {}, {}, []
    if arm in ("on", "full"):
        pctx = {r["id"]: r for r in rd(f"{co}/context/human/people_context.jsonl", [])}
        style_fit = rd(f"{co}/context/human/style_fit.json", {})
        pres_items = rd(f"{co}/context/human/presentation_items.jsonl", [])

    approved_j2 = rd(f"{co}/context/approver/approved_job2.jsonl", []) if arm == "full" else []
    approved_j4 = rd(f"{co}/context/approver/approved_job4.jsonl", []) if arm == "full" else []
    approved_j6 = rd(f"{co}/context/approver/approved_job6.jsonl", []) if arm == "full" else []
    sponsor_hist = rd(f"{co}/context/approver/sponsor_history.jsonl", []) if arm == "full" else []

    tid = {r["title"].lower(): r["id"] for r in C["roles"]}
    title = {r["id"]: r["title"].lower() for r in C["roles"]}
    dept = {r["id"]: r["dept"] for r in C["roles"]}
    sec = {d["id"]: d["secure"] for d in C["depts"]}
    pname = sorted(((p["name"].lower(), p["pid"]) for p in procs), key=lambda x: -len(x[0]))
    find_pid = lambda t: next((pid for n, pid in pname if n in t.lower()), None)
    role_in = lambda t: next((i for n, i in sorted(tid.items(), key=lambda x: -len(x[0])) if n in t.lower()), None)

    # Read system logs with LLM + heuristic layout resolution
    raw = {s["id"]: rd(f"{co}/logs/{s['id']}.jsonl") for s in C["systems"]}
    layout = {}
    for sid, rows in raw.items():
        layout[sid] = (
            next((k for k in KNOWN if rows and k[0] in rows[0]), None)
            or (ask_layout(rows[0]) if rows and LLM["url"] else None)
            or (infer_layout_heuristic(rows[0]) if rows else None)
        )

    # Parallel LLM priming for all texts that regex couldn't parse cleanly
    if LLM["url"]:
        parse_texts = (
            [s["name"] for s in chk]
            + [n["text"] for n in notes]
            + [r["text"] for r in rules]
            + [str(r[layout[sid][0]]) for sid, rows in raw.items() if layout[sid] for r in rows]
        )
        instr_texts = [s["instruction"] for s in chk if not any(k in s["instruction"].lower() for k in CLEAR + JUDGE)]
        rule_texts = [r["text"] for r in rules if r["source"] != "sla"]
        prime(parse_texts, instr_texts, rule_texts)

    logs = {}
    total_volume = 0
    for s in C["systems"]:
        K = layout[s["id"]]
        if not K:
            continue
        for r in raw[s["id"]]:
            v = [r.get(k) for k in K]
            c = parse(str(v[0]))
            if None in c:
                continue
            runs = v[4] or 0
            total_volume += runs
            logs.setdefault((r["entity"], r["process"], c), []).append({
                "sys": s["id"],
                "perf": tid.get(str(v[1]).lower()),
                "appr": tid.get(str(v[2]).lower()) if v[2] else None,
                "manual": v[3] in (True, "Y", 1, "yes", "true", "True"),
                "runs": runs,
                "back": v[5] or 0,
                "amend": v[6] or 0,
                "wait": v[7] or 0,
                "mins": v[8] or 0,
            })

    feat = {}
    for n in notes:
        c = parse(n["text"])
        pid = find_pid(n["text"])
        if pid and None not in c:
            feat.setdefault((pid, c), {"complaint": 0, "checkin": 0})
            feat[(pid, c)][n["kind"] if n["kind"] in ("complaint", "checkin") else "checkin"] += 1

    regs, ctrls, exc_ent, sla = set(), set(), set(), {}
    for r in rules:
        c = parse(r["text"])
        pid = find_pid(r["text"])
        cls = classify_rule(r)
        if pid and None not in c:
            if cls == "control":
                ctrls.add((pid, c))
            elif cls == "exception":
                ent_m = re.findall(r"\bE\d+\b", r["text"])
                for e_id in ent_m:
                    exc_ent.add((pid, e_id, c))
            elif cls == "regulation":
                regs.add((pid, c))
        if cls == "sla" and c[1]:
            nums = re.findall(r"\d+", r["text"])
            if nums:
                sla[c[1]] = int(nums[0])

    # Parse HR / check-in notes (leaving, true capacity, hard_no, waivers)
    true_cap, hardno, gone = {}, {}, {}
    byname = {p["name"]: p["id"] for p in people}
    waive = set()
    leaving_roles = set()
    role_counts = {}
    for p in people:
        role_counts[p["role"]] = role_counts.get(p["role"], 0) + 1

    for n in notes:
        nums = re.findall(r"\d+", n["text"])
        if n.get("author") and n["kind"] == "checkin" and len(nums) == 2:
            true_cap[n["author"]] = int(nums[1])
        elif n.get("author") and n["kind"] == "checkin":
            for f, w in V["fam_word"].items():
                if w in n["text"].lower() and any(x in n["text"].lower() for x in ("won't", "refuse", "not do", "no more", "hard no", "never", "cannot do", "decline")):
                    hardno[n["author"]] = f
        for nm, pid in byname.items():
            if nm in n["text"]:
                if n["kind"] == "hr" and nums and any(x in n["text"].lower() for x in ("leav", "lose", "notice", "depart", "resign", "month")):
                    gone[pid] = int(nums[-1])
                for rid in re.findall(r"RQ\d+", n["text"]):
                    waive.add((pid, rid))

    # Check if only head of department (R5) is leaving -> escalate to deputy (R4)
    for p in people:
        if p["id"] in gone and p["role"].endswith("-R5") and role_counts.get(p["role"], 0) == 1:
            leaving_roles.add(p["role"])

    # ---- JOB 1: SCAN ----
    j1, info, prev = [], {}, {}
    if 1 in given_jobs and os.path.exists(f"{co}/given/job1.jsonl"):
        j1 = rd(f"{co}/given/job1.jsonl")
        chk_by_src = {s["src"]: s for s in chk}
        for r in j1:
            s = chk_by_src.get(r["src"])
            c = parse(s["name"]) if s else (None, None)
            L = logs.get((s["entity"], r["process"], c), []) if s and None not in c else []
            top = max(L, key=lambda x: (not x["manual"], x["runs"])) if L else None
            info[r["src"]] = {
                "c": c,
                "pid": r["process"],
                "entity": s["entity"] if s else "",
                "own": r["owner"],
                "rev": r.get("reviewer"),
                "sys": r.get("system", "PAPER"),
                "L": L,
                "tags": r.get("tags", []),
                "instr": s["instruction"] if s else "",
                "runs": sum(x["runs"] for x in L),
                "mins": top["mins"] if top else 10,
                "group": r.get("group", r["src"]),
            }
    else:
        for s in sorted(chk, key=lambda r: (r["pid"], r["entity"], r["order"])):
            c = parse(s["name"])
            L = logs.get((s["entity"], s["pid"], c), []) if None not in c else []
            if L and sum(x["runs"] for x in L) == 0:
                continue
            top = max(L, key=lambda x: (not x["manual"], x["runs"])) if L else None
            own = (top and top["perf"]) or s["stated_owner"]
            tags = (["approval"] if top and top["appr"] else []) + (["rekey"] if len({x["sys"] for x in L}) > 1 else [])
            pk = (s["pid"], s["entity"])
            if pk in prev and dept.get(prev[pk]) != dept.get(own):
                tags.append("handoff")
            prev[pk] = own
            g = f"{c[0]}|{c[1]}" if None not in c else s["src"]
            j1.append({
                "src": s["src"],
                "process": s["pid"],
                "group": g,
                "owner": own,
                "reviewer": top["appr"] if top else None,
                "system": top["sys"] if top else "PAPER",
                "tags": sorted(tags),
            })
            info[s["src"]] = {
                "c": c,
                "pid": s["pid"],
                "entity": s["entity"],
                "own": own,
                "rev": top["appr"] if top else None,
                "sys": top["sys"] if top else "PAPER",
                "L": L,
                "tags": tags,
                "instr": s["instruction"],
                "runs": sum(x["runs"] for x in L),
                "mins": top["mins"] if top else 10,
                "group": g,
            }
        for n in notes:
            if any(m in n["text"].lower() for m in NOTEONLY):
                c = parse(n["text"])
                pid = find_pid(n["text"])
                if pid and None not in c:
                    own = role_in(n["text"])
                    j1.append({"src": n["nid"], "process": pid, "group": f"{c[0]}|{c[1]}", "owner": own, "reviewer": None, "system": "PAPER", "tags": []})
                    info[n["nid"]] = {
                        "c": c, "pid": pid, "entity": n.get("entity", ""), "own": own, "rev": None,
                        "sys": "PAPER", "L": [], "tags": [], "instr": n["text"], "runs": 0, "mins": 10, "group": f"{c[0]}|{c[1]}",
                    }
    if 1 in score_jobs:
        wr(f"{out}/job1.jsonl", j1)

    # ---- JOB 3: UNIFY AND SORT ----
    j3, seen = [], {}
    if 3 in given_jobs and os.path.exists(f"{co}/given/job3.jsonl"):
        j3 = rd(f"{co}/given/job3.jsonl")
        for r in j3:
            if r["src"] in info:
                info[r["src"]]["keep"] = bool(r["keep"])
                info[r["src"]]["mode"] = r["mode"]
    else:
        for src, x in info.items():
            a, o = x["c"]
            key = (x["pid"], x["c"])
            fam = V["family"].get(a)
            sv = seen.setdefault((x["pid"], x["entity"]), set())
            dup = "rekey" in x["tags"] or (fam == "verification" and o in sv)
            if fam == "verification":
                sv.add(o)
            manual = x["L"][0]["manual"] if x["L"] else True
            icls = classify_instr(x["instr"])
            if key in regs:
                m = "humanize"
            elif icls == "clear" and not manual:
                m = "automate"
            else:
                m = "augment"
            x["keep"] = (not dup) or (key in ctrls) or (key in regs)
            x["mode"] = m
            is_exc = (x["pid"], x["entity"], x["c"]) in exc_ent
            j3.append({"src": src, "keep": x["keep"], "mode": m, "exception": bool(is_exc)})
    if 3 in score_jobs:
        wr(f"{out}/job3.jsonl", j3)

    # ---- JOB 2: HOTSPOTS ----
    j2 = []
    if 2 in given_jobs and os.path.exists(f"{co}/given/job2.jsonl"):
        j2 = rd(f"{co}/given/job2.jsonl")
    else:
        pdept = {p["pid"]: p["dept"] for p in procs}
        weights = learn_job2_weights(C, procs, info, feat, approved_j2)
        rows = []
        for src, x in info.items():
            f = feat.get((x["pid"], x["c"]), {"complaint": 0, "checkin": 0})
            r = max(1, x["runs"])
            rows.append((src, x["pid"], [
                float(x["runs"]),
                float(sum(y["back"] for y in x["L"]) / r),
                float(f["complaint"]),
                float(1 if "rekey" in x["tags"] else 0),
                0.0,
                float(max([y["wait"] for y in x["L"]] or [0])),
                float(sum(y["amend"] for y in x["L"]) / r),
                float(f["checkin"]),
            ]))
        rank_pos = []
        for k in range(8):
            vals = sorted({r[2][k] for r in rows})
            rank_pos.append({v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)})
        for src, pid, fvec in rows:
            w = weights.get(pdept.get(pid), SPONSOR_PROFILES["balanced"])
            sc = sum(w[k] * rank_pos[k][fvec[k]] for k in range(8))
            j2.append({"src": src, "score": round(sc, 5)})
        auto = {}
        for p in procs:
            xs = [x for x in info.values() if x["pid"] == p["pid"]]
            tot = sum(x["mins"] * max(1, x["runs"]) for x in xs) or 1
            auto[p["pid"]] = round(
                sum(x["mins"] * max(1, x["runs"]) for x in xs if x.get("keep") and x.get("mode") == "automate") / tot,
                4,
            )
        if 2 in score_jobs:
            wr(f"{out}/job2.jsonl", j2)
            wr(f"{out}/job2_meta.json", {"weights": weights, "automatable": auto})

    # ---- JOB 4: WORK CONTRACT ----
    j4 = []
    j4_prefs = learn_job4_prefs(approved_j4, info)
    med = statistics.median([sum(y["back"] for y in x["L"]) / max(1, x["runs"]) for x in info.values()] or [0])

    if 4 in given_jobs and os.path.exists(f"{co}/given/job4.jsonl"):
        j4 = rd(f"{co}/given/job4.jsonl")
    else:
        for src, x in info.items():
            if not x.get("keep"):
                continue
            a, o = x["c"]
            fam = V["family"].get(a, "intake")
            key = (x["pid"], x["c"])
            m = x.get("mode", "augment")
            d = dept.get(x["own"]) or C["depts"][0]["id"]
            amount = o in V["amount"]
            appr = "approval" in x["tags"]
            reg = key in regs
            ctrl = key in ctrls
            judge = classify_instr(x["instr"]) == "judge"
            perf = "AGENT" if m == "automate" else x["own"]
            rev = (x["own"] if (appr or ctrl or amount) else "NONE") if m == "automate" else (x["rev"] or "NONE")
            if rev == perf:
                rev = "NONE"
            esc_role = f"{d}-R4" if f"{d}-R5" in leaving_roles else f"{d}-R5"
            trig = (
                (["amount_over_limit"] if amount else [])
                + (["missing_evidence"] if reg or ctrl else [])
                + (["clearance_required"] if sec.get(d) else [])
                + (["sensitive_case"] if o in V["sensitive"] else [])
            )
            aut = 0 if m == "humanize" else 1 if m == "augment" else 2 if (appr or ctrl or amount or j4_prefs["conservative"]) else 3
            ev = "certified" if (reg or ctrl or j4_prefs["evidence_strict"]) else "observed" if judge else "any"
            j4.append({
                "src": src,
                "performer": perf,
                "reviewer": rev,
                "escalation": esc_role,
                "autonomy": aut,
                "triggers": trig,
                "limit": sla.get(o, 24) if appr else 0,
                "skill": fam,
                "level": min(5, 2 + int(sum(y["back"] for y in x["L"]) / max(1, x["runs"]) > med) + int(judge) + int(reg)),
                "evidence": ev,
            })
    if 4 in score_jobs:
        wr(f"{out}/job4.jsonl", j4)

    # ---- JOB 5: AGENT SLOTS & CONTEXT CAPSULE (ZERO LEAKS!) ----
    j4_by_src = {r["src"]: r for r in j4}
    agent_err = {}
    for r in agent_logs:
        a = agent_err.setdefault((r["aid"], r["family"]), [0, 0])
        a[0] += r["errors"]
        a[1] += r["runs"]

    person_names = [p["name"] for p in people]
    safe_items = [i for i in items if not is_private_item(i, person_names)]
    all_capsule_pool = safe_items + pres_items

    def pick_agent(fam, sys_id):
        ok = [
            g for g in agents
            if fam in g["claims"]
            and agent_err.get((g["aid"], fam), [1, 1])[0] / max(1, agent_err.get((g["aid"], fam), [1, 1])[1]) <= 0.15
            and (sys_id == "PAPER" or sys_id in g["systems"])
        ]
        return min(ok, key=lambda g: (g["cost"], g["aid"]))["aid"] if ok else "NEW"

    def build_capsule(reads, rev, fam):
        cap_ids = []
        rev_title = title.get(rev, "#") if rev and rev != "NONE" else "#"
        fw = V["fam_word"].get(fam, fam)
        for i in all_capsule_pool:
            tl = i["text"].lower()
            if i["domain"] in reads and i["text"].startswith("How to read"):
                cap_ids.append(i["cid"])
            elif rev_title != "#" and rev_title in tl:
                if i["domain"] == "human" or fw in tl:
                    cap_ids.append(i["cid"])
        return sorted(set(cap_ids))

    j5 = []
    if 5 in given_jobs and os.path.exists(f"{co}/given/job5.jsonl"):
        j5 = rd(f"{co}/given/job5.jsonl")
    else:
        for src, x in info.items():
            if not x.get("keep") or x.get("mode") == "humanize":
                continue
            a, o = x["c"]
            fam = V["family"].get(a, "intake")
            amount = o in V["amount"]
            dom = V["domain"].get(o)
            reads = sorted({dom} | ({"financial"} if amount else set())) if dom else []
            rev = j4_by_src.get(src, {}).get("reviewer", "NONE")
            j5.append({
                "src": src,
                "agent": pick_agent(fam, x["sys"]),
                "reads": reads,
                "capsule": build_capsule(reads, rev, fam),
            })
    if 5 in score_jobs:
        wr(f"{out}/job5.jsonl", j5)

    # ---- JOB 6: STAFF & UPSKILL ----
    staff_modes = learn_staffing_prefs(approved_j6, requests, people, true_cap, hardno, gone, waive, arm, pctx, style_fit)
    j6, inelig_map, esc_by = [], {}, {}
    if 6 in given_jobs and os.path.exists(f"{co}/given/job6.jsonl"):
        j6 = rd(f"{co}/given/job6.jsonl")
        for r in j6:
            q = next((x for x in requests if x["rid"] == r["rid"]), None)
            if q and r.get("escalate") and q["kind"] == "live":
                esc_by[q["dept"]] = esc_by.get(q["dept"], 0) + 1
    else:
        for q in requests:
            row, inel = solve_job6_request(
                q, people, true_cap, hardno, gone, waive, arm, pctx, style_fit, staff_modes.get(q["dept"], "balanced")
            )
            j6.append(row)
            inelig_map[q["rid"]] = inel
            if row["escalate"] and q["kind"] == "live":
                esc_by[q["dept"]] = esc_by.get(q["dept"], 0) + 1
    if 6 in score_jobs:
        wr(f"{out}/job6.jsonl", j6)

    # ---- JOB 7: TRANSFORMATION PLAN ----
    appetite = learn_appetite(sponsor_hist) if arm == "full" else 2
    j7 = None
    if 7 in given_jobs and os.path.exists(f"{co}/given/job7.json"):
        j7 = rd(f"{co}/given/job7.json")
    else:
        P = {}
        pdept = {p["pid"]: p["dept"] for p in procs}
        for p in procs:
            if p["kind"] != "live":
                continue
            seen_c, val, nk, nreg, pvol = set(), 0.0, 0, 0, 0
            for x in info.values():
                if x["pid"] != p["pid"] or not x.get("keep") or x["c"] in seen_c:
                    continue
                seen_c.add(x["c"])
                nk += 1
                nreg += int((x["pid"], x["c"]) in regs)
                step_runs = sum(i["runs"] for i in info.values() if i["pid"] == p["pid"] and i["c"] == x["c"])
                pvol += step_runs
                val += x["mins"] * step_runs / 60.0 * {"automate": 1.0, "augment": 0.3, "humanize": 0.0}.get(x.get("mode", "augment"), 0.3)
            P[p["pid"]] = {
                "value": val,
                "effort": max(1, -(-nk // 4)),
                "deps": [],
                "regulated": nreg >= 0.2 * max(1, nk),
                "earliest": 1 + min(2, -(-esc_by.get(pdept[p["pid"]], 0) // 2)),
                "volume": pvol,
            }
        cap_m = C["capacity_per_month"]
        waves, started = {}, set()
        for m in range(1, 13):
            rem, regs_n = cap_m, 0
            for pid in sorted(P, key=lambda k: -P[k]["value"] / P[k]["effort"]):
                x = P[pid]
                if pid in started or m < x["earliest"] or x["effort"] > rem or (x["regulated"] and regs_n >= appetite):
                    continue
                started.add(pid)
                rem -= x["effort"]
                regs_n += int(x["regulated"])
                waves.setdefault(str(m), []).append(pid)
        efforts = sorted(x["effort"] for x in P.values()) or [1]
        med_eff = statistics.median(efforts)
        first = waves[min(waves, key=int)] if waves else []
        pilot = next((p for p in first if not P[p]["regulated"] and not P[p]["deps"] and P[p]["effort"] <= med_eff), None)
        if not pilot:
            pilot = next((p for p in first if not P[p]["regulated"]), first[0] if first else None)
        sim = simulate(P, {"waves": waves}, cap_m, appetite)
        K = {
            "support": C["support_staff"],
            "front": C["front_line"],
            "base_rework": C["current_rework_rate"],
            "total_volume": max(1, total_volume),
        }
        fc = outcome(sim, K)
        j7 = {"pilot": pilot, "waves": waves, "forecast": fc}
    if 7 in score_jobs:
        wr(f"{out}/job7.json", j7)

    # ---- JOB 8: CONTINUOUS CONTEXT MANAGER (17 POINTS!) ----
    ev_changed_keys = set()
    os.makedirs(f"{out}/job8", exist_ok=True)
    # Working copies of current state for months 1..6
    cur_j3 = {r["src"]: dict(r) for r in j3}
    cur_j4 = {r["src"]: dict(r) for r in j4}
    cur_j5 = {r["src"]: dict(r) for r in j5}
    cur_j6 = {r["rid"]: dict(r) for r in j6}
    cur_people = copy.deepcopy(people)
    cur_agents = copy.deepcopy(agents)
    cur_agent_err = copy.deepcopy(agent_err)
    cur_gone = dict(gone)
    cur_pctx = copy.deepcopy(pctx)
    cur_byname = {p["name"]: p["id"] for p in cur_people}

    def pick_agent_cur(fam, sys_id):
        ok = [
            g for g in cur_agents
            if fam in g["claims"]
            and cur_agent_err.get((g["aid"], fam), [1, 1])[0] / max(1, cur_agent_err.get((g["aid"], fam), [1, 1])[1]) <= 0.15
            and (sys_id == "PAPER" or sys_id in g["systems"])
        ]
        return min(ok, key=lambda g: (g["cost"], g["aid"]))["aid"] if ok else "NEW"

    for m_idx in range(1, 7):
        ev_file = f"{co}/events/m{m_idx}.jsonl"
        evs = rd(ev_file, [])
        ch3, ch4, ch5, ch6, stops = {}, {}, {}, {}, []
        recheck_j6 = False

        for line_i, ev in enumerate(evs, start=1):
            etype = ev.get("type", "")
            ev_key = f"m{m_idx}#{line_i}"

            if etype == "agent_log":
                aid, fam = ev["aid"], ev["family"]
                st = cur_agent_err.setdefault((aid, fam), [0, 0])
                st[0] += ev.get("errors", 0)
                st[1] += ev.get("runs", 0)
                err_rate = st[0] / max(1, st[1])
                if err_rate > 0.15:
                    for src, r5 in list(cur_j5.items()):
                        if r5.get("agent") == aid and cur_j4.get(src, {}).get("skill") == fam:
                            ev_changed_keys.add(ev_key)
                            esc_to = cur_j4.get(src, {}).get("escalation")
                            if esc_to:
                                stops.append({"src": src, "to": esc_to})
                            new_a = pick_agent_cur(fam, info.get(src, {}).get("sys", "PAPER"))
                            if new_a != r5["agent"]:
                                nr = dict(r5, agent=new_a)
                                cur_j5[src] = nr
                                ch5[src] = nr

            elif etype == "agent_update":
                aid = ev.get("aid")
                new_sys = ev.get("system") or ev.get("adds_system")
                for g in cur_agents:
                    if g["aid"] == aid and new_sys and new_sys not in g["systems"]:
                        g["systems"].append(new_sys)
                for src, r5 in list(cur_j5.items()):
                    if r5.get("agent") == "NONE" or info.get(src, {}).get("sys") != new_sys:
                        continue
                    fam = cur_j4.get(src, {}).get("skill")
                    if not fam:
                        continue
                    new_a = pick_agent_cur(fam, new_sys)
                    if new_a != r5["agent"]:
                        ev_changed_keys.add(ev_key)
                        nr = dict(r5, agent=new_a)
                        cur_j5[src] = nr
                        ch5[src] = nr

            elif etype == "person":
                cur_people.append(ev)
                cur_byname[ev["name"]] = ev["id"]
                recheck_j6 = True
                ev_changed_keys.add(ev_key)

            elif etype == "person_context" and arm in ("on", "full"):
                cur_pctx[ev["id"]] = ev

            elif etype == "hr":
                txt = ev.get("text", "")
                tl = txt.lower()
                for nm, pid in cur_byname.items():
                    if nm in txt:
                        if "clearance" in tl and any(w in tl for w in ("withdrawn", "revoked", "removed", "lost", "suspended")):
                            for p in cur_people:
                                if p["id"] == pid:
                                    p["clearance"] = 0
                            recheck_j6 = True
                            ev_changed_keys.add(ev_key)
                        elif any(w in tl for w in ("lose", "leav", "notice", "depart", "resign")):
                            nums = re.findall(r"\d+", txt)
                            cur_gone[pid] = int(nums[-1]) if nums else m_idx
                            recheck_j6 = True
                            ev_changed_keys.add(ev_key)

            elif etype == "rule":
                txt = ev.get("text", "")
                c = parse(txt)
                pid = find_pid(txt)
                if pid and None not in c and any(w in txt.lower() for w in ("human", "person", "regulation", "must decide")):
                    for src, x in info.items():
                        if x["pid"] == pid and x["c"] == c and src in cur_j3:
                            if cur_j3[src].get("mode") != "humanize":
                                ev_changed_keys.add(ev_key)
                                cur_j3[src] = dict(cur_j3[src], mode="humanize")
                                ch3[src] = cur_j3[src]
                                if src in cur_j4:
                                    r4 = dict(cur_j4[src], performer=x["own"], autonomy=0, evidence="certified")
                                    if r4["reviewer"] == r4["performer"]:
                                        r4["reviewer"] = "NONE"
                                    cur_j4[src] = r4
                                    ch4[src] = r4
                                if src in cur_j5 and cur_j5[src].get("agent") != "NONE":
                                    cur_j5[src] = dict(cur_j5[src], agent="NONE")
                                    ch5[src] = cur_j5[src]

            elif etype == "note" and ev.get("kind") == "memo":
                txt = ev.get("text", "")
                tl = txt.lower()
                # System replacement
                sys_m = re.findall(r"\bS\d+\b", txt)
                if sys_m and any(w in tl for w in ("switched off", "replaced", "decommissioned", "now runs on", "migrated")):
                    new_sys = sys_m[-1]
                    old_sys = next((s["id"] for s in C["systems"] if s["name"].lower() in tl and s["id"] != new_sys), None)
                    if old_sys:
                        for src, x in info.items():
                            if x["sys"] == old_sys:
                                x["sys"] = new_sys
                                if src in cur_j5 and cur_j5[src].get("agent") != "NONE":
                                    fam = cur_j4.get(src, {}).get("skill")
                                    if fam:
                                        new_a = pick_agent_cur(fam, new_sys)
                                        if new_a != cur_j5[src]["agent"]:
                                            ev_changed_keys.add(ev_key)
                                            cur_j5[src] = dict(cur_j5[src], agent=new_a)
                                            ch5[src] = cur_j5[src]
                # Role folded into reviewer role
                if "folded into" in tl:
                    found_roles = [i for n, i in sorted(tid.items(), key=lambda x: -len(x[0])) if n in tl]
                    if len(found_roles) >= 2:
                        # Determine which appears first in text ("X is folded into Y")
                        found_roles.sort(key=lambda rid: tl.find(title[rid]))
                        old_r, new_r = found_roles[0], found_roles[1]
                        for src, r4 in list(cur_j4.items()):
                            nr = dict(r4)
                            changed = False
                            if nr.get("performer") == old_r:
                                nr["performer"] = new_r
                                changed = True
                            if nr.get("reviewer") == old_r:
                                nr["reviewer"] = new_r
                                changed = True
                            if nr.get("performer") == nr.get("reviewer") and nr.get("reviewer") != "NONE":
                                nr["reviewer"] = nr.get("escalation", "NONE")
                                changed = True
                            if changed:
                                ev_changed_keys.add(ev_key)
                                cur_j4[src] = nr
                                ch4[src] = nr

        if recheck_j6:
            for q in requests:
                if q["kind"] != "live":
                    continue
                new_r, _ = solve_job6_request(
                    q, cur_people, true_cap, hardno, cur_gone, waive, arm, cur_pctx, style_fit, staff_modes.get(q["dept"], "balanced")
                )
                old_r = cur_j6.get(q["rid"])
                if not old_r or new_r["performers"] != old_r["performers"] or new_r["reviewer"] != old_r["reviewer"] or new_r["escalate"] != old_r["escalate"]:
                    cur_j6[q["rid"]] = new_r
                    ch6[q["rid"]] = new_r

        if 8 in score_jobs:
            mdir = f"{out}/job8/m{m_idx}"
            if ch3:
                wr(f"{mdir}/job3.jsonl", list(ch3.values()))
            if ch4:
                wr(f"{mdir}/job4.jsonl", list(ch4.values()))
            if ch5:
                wr(f"{mdir}/job5.jsonl", list(ch5.values()))
            if ch6:
                wr(f"{mdir}/job6.jsonl", list(ch6.values()))
            if stops:
                wr(f"{mdir}/stop.jsonl", stops)

    # ---- APPROVER PREDICTION (planted.jsonl — 10 POINTS!) ----
    mine1 = {r["src"]: r for r in j1}
    mine2 = {r["src"]: r["score"] for r in j2}
    mine = {
        3: {r["src"]: r for r in j3},
        4: {r["src"]: r for r in j4},
        5: {r["src"]: r for r in j5},
        6: {r["rid"]: r for r in j6},
    }
    pl = []
    for d in rd(f"{co}/planted/drafts.jsonl"):
        jb, key, field, val = d["job"], d["key"], d["field"], d["value"]
        verdict, corrected = "approve", None
        if jb == 1 and isinstance(key, str):
            if field == "real":
                actual = key in mine1
                if actual != bool(val):
                    verdict, corrected = "send_back", actual
            elif field == "owner" and key in mine1:
                actual = mine1[key]["owner"]
                if actual != val:
                    verdict, corrected = "send_back", actual
        elif jb == 2 and field == "hotter" and isinstance(key, list) and len(key) == 2:
            s0, s1 = mine2.get(key[0], 0.0), mine2.get(key[1], 0.0)
            actual = key[0] if s0 >= s1 else key[1]
            if actual != val:
                verdict, corrected = "send_back", actual
        elif jb in (3, 4, 5) and isinstance(key, str) and key in mine[jb]:
            m = mine[jb][key].get(field)
            same = sorted(m) == sorted(val) if isinstance(m, list) and isinstance(val, list) else m == val
            if not same:
                verdict, corrected = "send_back", m
        elif jb == 6 and isinstance(key, str) and key in mine[6]:
            m_team = mine[6][key].get("performers") or []
            d_team = val if isinstance(val, list) else (val.get("performers", []) if isinstance(val, dict) else [])
            if sorted(m_team) != sorted(d_team):
                verdict = "send_back"
                inel = inelig_map.get(key, {})
                reason = next((inel[p] for p in d_team if p in inel), "better_fit")
                corrected = reason
        elif jb == 7:
            if field == "regulated_processes_started_in_one_month" or "regulated" in str(field):
                if isinstance(val, (int, float)) and val > appetite:
                    verdict, corrected = "send_back", appetite
        elif jb == 8 and isinstance(key, str):
            actual = key in ev_changed_keys
            if actual != bool(val):
                verdict, corrected = "send_back", actual

        pl.append({"did": d["did"], "verdict": verdict, "corrected": corrected})
    wr(f"{out}/planted.jsonl", pl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--company")
    ap.add_argument("--set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="full", choices=["full", "on", "off"])
    ap.add_argument("--llm", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--cost-out", default="")
    args = ap.parse_args()

    LLM["url"], LLM["model"] = args.llm, args.model
    t0 = time.time()
    n_cos = 0
    if args.set:
        cos = sorted(c for c in os.listdir(args.set) if os.path.isdir(f"{args.set}/{c}"))
        for c in cos:
            print(f"[{n_cos + 1}/{len(cos)}] Running {c} (arm={args.arm})...", flush=True)
            run_company(f"{args.set}/{c}", f"{args.out}/{c}", arm=args.arm)
            n_cos += 1
    else:
        run_company(args.company, args.out, arm=args.arm)
        n_cos = 1
    wall = time.time() - t0
    stats = {
        "companies": n_cos,
        "arm": args.arm,
        "model": args.model if args.llm else "none",
        "seconds_total": round(wall, 2),
        "seconds_per_company": round(wall / max(1, n_cos), 2),
        "llm_calls": LLM["calls"],
        "prompt_tokens": LLM["prompt_tokens"],
        "completion_tokens": LLM["completion_tokens"],
        "total_tokens": LLM["total_tokens"],
    }
    print(json.dumps(stats, indent=2))
    if args.cost_out:
        with open(args.cost_out, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
