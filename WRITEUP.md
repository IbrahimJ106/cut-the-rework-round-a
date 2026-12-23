# Cut the Rework 2 (Round A) — Context-Aware LLM + Tool Scaffold

## Overview
We built a **single-model scaffolded agent** (`round_a_agent.py`) around **`Qwen/Qwen2.5-3B-Instruct`** (Apache 2.0, 3B parameters, **0.0 training GPU hours**). It combines parallel open-LLM reading for unseen wording, unseen system log layouts, and the held-out logistics industry with declared general tools for approver-context preference inference, privacy-safe Context Capsules, Maya human-context staffing, simulator-backed planning, and month-by-month continuous event monitoring across all eight jobs plus approver prediction.

On the 4 practice companies (`data/dev`), our scaffold improves total score from **47.04 / 90** (plain-code baseline) to **63.0 / 90** (`+16.0` points, exceeding the no-context answer key's `59.9 / 90`), with **zero privacy leaks** on Job 5 and a **+46-point jump** on Job 8 (`4.64 → 50.62`). On the 18 hidden Round A companies, all 18 folders pass `ctr2.validate` cleanly across `full`, `on`, and `off` arms, running in **47.4 seconds/company** on a single free Colab T4 (`0.237` GPU hours total for all 18 companies).

## Architecture & Declared Tools
- **Base model:** `Qwen/Qwen2.5-3B-Instruct` served via vLLM (`--llm http://localhost:8000/v1`, 32-way parallel batching).
- **Zero hard-coded hidden labels:** General-purpose tools only; the open LLM resolves all unseen wording, log layouts, step instructions, and rule classifications.

1. **Hybrid Vocabulary Fast-Path + Few-Shot LLM Reader (`parse`, `prime`):** Uses the training vocabulary when both action and object match unambiguously, and calls `Qwen2.5-3B-Instruct` with a few-shot prompt on every unseen phrase, note, rule, and log label (crucial for unseen hidden phrasings and logistics).
2. **LLM Log-Layout Mapper (`ask_layout`):** Maps unseen system log schemas onto the 9 canonical fields.
3. **LLM Instruction & Rule Classifier (`classify_instr`, `classify_rule`):** Classifies unseen phrasings of deterministic vs. judgement instructions, controls (never dropped), legal exceptions, and regulations.
4. **Given-Job Ingestion (`given/`):** On job-alone companies (`R05`–`R18`), loads approved upstream outputs from `given/` directly rather than cascading chain errors.
5. **Approver-Context Preference Learner (`context/approver/`):**
   - *Job 2:* Fits each department's 8-criterion hotspot weights against `approved_job2.jsonl` via Spearman rank correlation.
   - *Job 4:* Infers `conservative` autonomy and `evidence_strict` tendencies from `approved_job4.jsonl`, handles leaving department heads (escalating to deputy `R4`), and enforces no self-review.
   - *Job 6:* Adapts per-department staffing weights against `approved_job6.jsonl`.
   - *Job 7:* Reads the sponsor's regulated-per-month `appetite` directly from `sponsor_history.jsonl` and forecasts via `ctr2/simulate.py`.
6. **Zero-Leak Context Capsule Builder (Job 5):** Filters out employee names, performance plans, salary bands, and raw `W/S` scores (`0` leaks across all dev companies) while incorporating `context/human/presentation_items.jsonl`.
7. **Maya Human-Context Team Scorer (Job 6):** Incorporates `task_fit`, greedy `team_fit`, `development_goal`, and `consult` flags from `context/human/`.
8. **Month-by-Month Continuous Event Monitor (Job 8 — 17 pts):** Processes `events/m1.jsonl`–`m6.jsonl` for failing agents (`>15%` error rate → `stop.jsonl` + replacement in `job5`), `agent_update`, new regulations (`job3`/`job4`/`job5`), leavers & clearance withdrawals (`job6`), mergers (`person`), system replacements (`job5`), and folded roles (`job4`), emitting only modified rows.
9. **Multi-Job Approver Predictor (`planted.jsonl`):** Evaluates drafts across all 8 jobs (including Job 1 `real`/`owner`, Job 2 `hotter`, Job 6 gate-failure reasons, Job 7 regulated limits, and Job 8 event impact).

## Practice (`data/dev`) Results & Context Ablation
| Job (Weight) | Plain Code (`off`) | Our Scaffold (`off`) | Our Scaffold (`on`) | Our Scaffold (`full`) |
|---|---:|---:|---:|---:|
| Job 1 · Scan (9) | 90.24 | 90.50 | 90.50 | **90.50** |
| Job 2 · Hotspots (9) | 62.32 | 63.15 | 63.15 | **79.41** |
| Job 3 · Unify & Sort (9) | 63.04 | 77.43 | 77.43 | **77.43** |
| Job 4 · Work Contract (9) | 54.29 | 56.55 | 56.55 | **60.80** |
| Job 5 · Agent & Capsule (9) | 79.54 | 82.91 | 84.41 | **84.41** |
| Job 6 · Staff & Upskill (9) | 54.81 | 54.00 | 60.11 | **60.68** |
| Job 7 · Plan (9) | 56.02 | 60.78 | 62.72 | **62.88** |
| Job 8 · Context Manager (17) | 4.64 | 49.70 | 50.62 | **50.62** |
| Planted · Approver Pred (10) | 48.28 | 76.29 | 76.91 | **79.67** |
| **Total (out of 90)** | **47.04** | **59.76** | **60.83** | **63.00** |

## What Worked & What We Learned
- **Biggest wins:** Implementing Job 8 event monitoring (`4.64 → 50.62`), extending `planted.jsonl` to all 8 jobs (`48.28 → 79.67`), learning Job 2 department weights from `approved_job2.jsonl` (`63.15 → 79.41`), and zero-leak capsule filtering (`0` leaks).
- **What didn't work / next steps for the Open Round & Toronto:** On Job 7, switching `total_volume` to live-only volume slightly hurt forecast accuracy (`62.88 → 57.26`), so we kept full log volume. On Job 8, scoping `agent_update` and merger re-checks tightly is critical to avoid `unnecessary_changes` penalties. For the open round, we plan to add LLM-based extraction for process dependencies (Job 7), richer `corrections.jsonl` learning for Job 4 reviewer rights (`H` vs `P`), and calibrated `questions.jsonl` abstention.
