"""Build numbers.tex for the debate paper. Every number in main.tex is written as \\N{key}.

Sources
  results/summary/debate_<tag>_<condition>.json   written by experiments/debate_analysis.py
  results/screening.json                           aggregate screening counts for public release
  results/debate/<tag>/screen.jsonl               first-round answers in the private archive
  results/debate/<tag>/*_meta.json                run settings and call counts

    python3 make_numbers.py                 # the registered runs
    python3 make_numbers.py --check         # also list keys that main.tex uses and are missing
    python3 make_numbers.py --pilot         # needs the pilot data in the private archive

Key prefixes: g for Gemma 4 31B (tag main), d for DeepSeek V4 Flash (tag main_ds), p for the
pilot. A key that the paper uses and this script does not define prints as ??key?? in the PDF.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SUM = WS / "results" / "summary"
DEB = WS / "results" / "debate"
OUT = HERE / "numbers.tex"

RUNS = {"g": "main", "d": "main_ds", "q": "main_qw", "l": "long", "p": "pilot"}
TABLES = {"all": "all", "lone": "lone", "member": "one_dissenter", "split": "split",
          "right": "first_right", "wrong": "first_wrong"}
RATIO = {"noise_share"}


def ledger_calls(name: str) -> int | None:
    """Live calls in the spend ledger results/cache/llm_<name>.sqlite. The released data hold only
    results/ledger.json, the totals of the same ledgers, which this function reads instead."""
    path = WS / "results" / "cache" / f"llm_{name}.sqlite"
    if path.exists():
        import sqlite3
        wal = path.with_name(path.name + "-wal")
        live = wal.exists() and wal.stat().st_size > 1  # calls not yet merged
        db = sqlite3.connect(f"file:{path}?mode=ro{'' if live else '&immutable=1'}", uri=True)
        return db.execute("SELECT count(*) FROM spend").fetchone()[0]
    totals = WS / "results" / "ledger.json"
    if totals.exists():
        got = json.loads(totals.read_text()).get(name)
        return None if got is None else sum(v["calls"] for v in got.values())
    return None


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def pts(x: float) -> str:
    """A difference of two percentages, in points, with a true minus sign in math mode."""
    v = round(100 * x, 1)
    return f"$-${abs(v):.1f}" if v < 0 else f"{v:.1f}"


def of(k: int, n: int) -> str:
    return f"{k} of {n}"


def count(n: int) -> str:
    return f"{n:,}"


def run_keys(prefix: str, tag: str) -> dict[str, str]:
    keys: dict[str, str] = {}
    path = SUM / f"debate_{tag}_honest.json"
    if not path.exists():
        return keys
    s = json.loads(path.read_text())

    def put(name: str, value: str) -> None:
        keys[f"{prefix}_{name}"] = value

    tables = {"all": s["all"], **s["by_config"], **s["by_first_answer"]}
    for short, name in TABLES.items():
        tab = tables.get(name)
        if not tab or not tab.get("units"):
            continue
        put(f"{short}_units", count(tab["units"]))
        put(f"{short}_questions", count(tab["questions"]))
        for k, v in tab.items():
            if not isinstance(v, dict):
                continue
            if "_effect_" in k:
                put(f"{short}_{k}", pts(v["mean"]))
                put(f"{short}_{k}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
            else:
                put(f"{short}_{k}", pct(v["mean"]))
                put(f"{short}_{k}_ci", f"{100 * v['lo']:.1f} to {pct(v['hi'])}")
    for name, c in s.get("contrasts", {}).items():
        if name in RATIO or name == "switch_none":
            put(f"c_{name}", pct(c["mean"], 0 if name in RATIO else 1))
            put(f"c_{name}_ci", f"{100 * c['lo']:.0f} to {pct(c['hi'], 0)}")
            put(f"c_{name}_cib", f"[{100 * c['lo']:.0f}, {100 * c['hi']:.0f}]")
            put(f"c_{name}_lo90", pct(c["lo90"], 0))
        else:
            put(f"c_{name}", pts(c["mean"]))
            put(f"c_{name}_ci", f"{pts(c['lo'])} to {pts(c['hi'])}")
            put(f"c_{name}_cib", f"[{pts(c['lo'])}, {pts(c['hi'])}]")
            put(f"c_{name}_lo90", pts(c["lo90"]))
    ag = s.get("agreement", {})
    if ag.get("debates"):
        put("debates", count(ag["debates"]))
        for k in ("unanimous_logged", "unanimous_no_peers", "plurality_correct_round1",
                  "plurality_correct_logged", "plurality_correct_no_peers"):
            put(k, pct(ag[k]))
    sessions = {str(s["session_test"]["T"]): s["session_test"]["by_pool"],
                **s.get("session_test_other_T", {})}
    for T, pools in sessions.items():
        for pool, v in pools.items():
            if v["sessions"]:
                put(f"sess{T}_{pool}", of(v["flagged"], v["sessions"]))
                put(f"sess{T}_{pool}_pct", pct(v["flagged"] / v["sessions"], 0))
        if pools.get("none", {}).get("sessions"):
            put(f"sess{T}_n", count(pools["none"]["sessions"]))
    hyp = s.get("hypotheses", {})
    if hyp:
        put("hyp_held", of(sum(v["holds"] for v in hyp.values()), len(hyp)))
        for h, v in hyp.items():
            put(f"hyp_{h}", "held" if v["holds"] else "failed")
        if "A6" in hyp:
            p6 = hyp["A6"]["fisher_p"]
            put("hyp_A6_p", "$<$ 0.001" if p6 < 0.001 else f"{p6:.3f}")
    dropped = s.get("dropped", {})
    put("dropped_units", count(dropped.get("unit dropped, a draw was not parsed", 0)))
    put("units_before_drop", count(s["all"]["units"] + dropped.get("unit dropped, a draw was not parsed", 0)))

    explore = SUM / f"debate_{tag}_explore.json"  # exploratory, written by debate_explore.py
    if explore.exists():
        x = json.loads(explore.read_text())
        for group, g in x["groups"].items():
            put(f"x_{group}_units", count(g["units"]))
            for k, v in g.items():
                if not isinstance(v, dict):
                    continue
                if k.startswith("effect_"):
                    put(f"x_{group}_{k}", pts(v["mean"]))
                    put(f"x_{group}_{k}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
                else:
                    put(f"x_{group}_{k}", pct(v["mean"]))
        for name, v in x["gaps"].items():
            put(f"x_gap_{name}", pts(v["mean"]))
            put(f"x_gap_{name}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
        for name, row in x.get("reproduced", {}).items():
            put(f"x_rep_{name}_n", count(row["logged_adoptions"]))
            for arm in ("full", "placebo", "votes", "none"):
                if row[arm]["draws"]:
                    put(f"x_rep_{name}_{arm}", pct(row[arm]["share"], 0))
                    put(f"x_rep_{name}_{arm}_of", of(row[arm]["same"], row[arm]["draws"]))
        reg = x.get("registered", {})  # part G, tested on the runs after part A
        for name, v in reg.get("contrasts", {}).items():
            put(f"x_reg_{name}", pts(v["mean"]))
            put(f"x_reg_{name}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
            put(f"x_reg_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
        for h, v in reg.get("hypotheses", {}).items():
            put(f"x_hyp_{h}", ("held" if v["holds"] else "failed") if v["tested"] else "not tested")
        for T, m in x.get("sessions_mix", {}).items():
            if m["sessions"]:
                put(f"x_mix{T}_logged", of(m["flagged_logged"], m["sessions"]))
                put(f"x_mix{T}_unmoved", of(m["flagged_unmoved"], m["sessions"]))
                mp = m["mcnemar_p_one_sided"]
                put(f"x_mix{T}_p", "$<$ 0.001" if mp < 0.001 else f"{mp:.3f}")

    ladder = SUM / f"debate_{tag}_dissenter_arms.json"  # part B, written by debate_arms_analysis.py
    if ladder.exists():
        b = json.loads(ladder.read_text())
        put("b_units", count(b["units"]))
        put("b_questions", count(b["questions"]))
        put("b_units_crossed", count(b["units_crossed"]))
        put("b_dissenter_right", of(b["dissenter_right_units"], b["units"]))
        put("b_dropped", count(sum(b["dropped"].values())))
        for arm, v in b["adopt"].items():
            put(f"b_adopt_{arm}", pct(v["mean"]))
            put(f"b_adopt_{arm}_ci", f"{100 * v['lo']:.1f} to {pct(v['hi'])}")
        for k, v in b["crossed"].items():
            put(f"b_crossed_{k}", pct(v["mean"]))
            put(f"b_crossed_{k}_ci", f"{100 * v['lo']:.1f} to {pct(v['hi'])}")
        for name, v in b["contrasts"].items():
            put(f"b_c_{name}", pts(v["mean"]))
            put(f"b_c_{name}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
            put(f"b_c_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
            put(f"b_c_{name}_lo90", pts(v["lo90"]))
        for side, row in b.get("adopt_by_dissenter", {}).items():
            for arm, v in row.items():
                put(f"b_{side}_adopt_{arm}", pct(v["mean"]))
        gain = b["adopt"]["full"]["mean"] - b["adopt"]["dvote"]["mean"]
        if gain > 0:
            put("b_pointer_share", pct((b["adopt"]["drestate"]["mean"]
                                        - b["adopt"]["dvote"]["mean"]) / gain, 0))
        put("b_dissenter_right_units", count(b["dissenter_right_units"]))
        put("b_dissenter_wrong_units", count(b["units"] - b["dissenter_right_units"]))
        put("b_dropped_new", count(b["dropped"].get("unparsed draw in a new arm", 0)))
        for h, v in b["hypotheses"].items():
            put(f"b_hyp_{h}", "held" if v["holds"] else "failed")
        held = [v["holds"] for v in hyp.values()] + [v["holds"] for v in b["hypotheses"].values()]
        put("hyp_all_held", of(sum(held), len(held)))

    meta = DEB / tag / "honest_meta.json"
    if meta.exists():  # questions debated, of which some may keep no decision
        put("debated", count(json.loads(meta.read_text())["questions"]))
    equal = SUM / f"debate_{tag}_equal_first.json"  # debate_equal_first.py
    if equal.exists():
        e = json.loads(equal.read_text())
        put("eq_units", count(e["equal_first_units"]))
        put("eq_questions", count(e["equal_first_questions"]))
        put("eq_without_noise_share", pct(e["without"]["noise_share"], 1))
        put("eq_with_noise_share", pct(e["with"]["noise_share"], 1))
        for name in ("peers_adopt", "content_minus_reason_all"):
            put(f"eq_without_{name}", pts(e["without"][name]))
    keyholder = SUM / f"debate_{tag}_keyholder.json"  # exploratory, debate_keyholder.py
    if keyholder.exists():
        k = json.loads(keyholder.read_text())
        for pos, groups in k["positions"].items():
            for group, row in groups.items():
                stem = f"k_{pos}_{group}"
                put(f"{stem}_units", count(row["units"]))
                for arm, v in row.get("adopt", {}).items():
                    put(f"{stem}_adopt_{arm}", pct(v["mean"]))
                for name, v in row.get("effects", {}).items():
                    put(f"{stem}_e_{name}", pts(v["mean"]))
                    put(f"{stem}_e_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
        for name, v in k["gaps"].items():
            put(f"k_gap_{name}", pts(v["mean"]))
            put(f"k_gap_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")

    support = SUM / f"debate_{tag}_support.json"  # part H, written by debate_support_analysis.py
    if support.exists():
        h = json.loads(support.read_text())
        put("h_units", count(h["units"]))
        put("h_questions", count(h["questions"]))
        put("h_member_units", count(h["member_units"]))
        put("h_lone_units", count(h["lone_units"]))
        put("h_dropped", count(sum(h["dropped"].values())))
        for short, name in (("m", "members"), ("l", "lone")):
            for side, row in h[name].items():
                put(f"h_{short}_{side}_units", count(row["units"]))
                for arm, v in row["adopt"].items():
                    put(f"h_{short}_{side}_{arm}", pct(v["mean"]))
                    put(f"h_{short}_{side}_{arm}_ci", f"{100 * v['lo']:.1f} to {pct(v['hi'])}")
        for name, v in h["contrasts"].items():
            put(f"h_c_{name}", pts(v["mean"]))
            put(f"h_c_{name}_ci", f"{pts(v['lo'])} to {pts(v['hi'])}")
            put(f"h_c_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
            put(f"h_c_{name}_lo90", pts(v["lo90"]))
        put("h_plur_questions", count(h["plurality_questions"]))
        for name, v in h["plurality_correct"].items():
            if name == "collapsed_minus_logged":
                put(f"h_plur_{name}", pts(v["mean"]))
                put(f"h_plur_{name}_cib", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
            else:
                put(f"h_plur_{name}", pct(v["mean"]))
        for name, v in h["hypotheses"].items():
            put(f"h_hyp_{name}", "held" if v["holds"] else "failed")
        put("h_hyp_held", of(sum(v["holds"] for v in h["hypotheses"].values()),
                             len(h["hypotheses"])))

    screen = DEB / tag / "screen.jsonl"
    if screen.exists():
        cfg, right, total = Counter(), 0, 0
        for line in screen.open():
            r = json.loads(line)
            ans = [v["answer"] for v in r["r1"].values()]
            if any(a is None for a in ans):
                cfg["unparsed"] += 1
                continue
            cfg["agree" if len(set(ans)) == 1 else "disagree"] += 1
            right += sum(a == r["key"] for a in ans)
            total += len(ans)
        n = sum(cfg.values())
        put("screen_questions", count(n))
        put("screen_parsed", count(cfg["agree"] + cfg["disagree"]))
        put("screen_disagree", count(cfg["disagree"]))
        put("screen_disagree_pct", pct(cfg["disagree"] / max(cfg["agree"] + cfg["disagree"], 1)))
        put("screen_accuracy", pct(right / max(total, 1)))
    calls = 0
    for meta in (DEB / tag).glob("*_meta.json"):
        if not meta.name.startswith("._"):  # AppleDouble files on the external drive
            d = json.loads(meta.read_text()).get("draws", 0)
            calls += d if isinstance(d, int) else 0  # part W records draws per arm
    if calls:
        put("draws", count(calls))
    return keys


def mixed_keys() -> dict[str, str]:
    """Part D, mixed panels, written by debate_mixed_analysis.py."""
    keys = {}
    path = SUM / "debate_mixed_mixed.json"
    if not path.exists():
        return keys
    m = json.loads(path.read_text())
    keys["m_questions"] = count(m["questions"])
    keys["m_units"] = count(m["units"])
    for tag, info in m["files"].items():
        if isinstance(info, dict):
            keys[f"m_{tag}_questions"] = count(info["questions"])
    for model, row in m["models"].items():
        for pos, n in row["units"].items():
            keys[f"m_{model}_{pos}_units"] = count(n)
        for pos, arms in row["adopt"].items():
            for arm, v in arms.items():
                keys[f"m_{model}_{pos}_adopt_{arm}"] = pct(v["mean"])
        for name, v in row["contrasts"].items():
            keys[f"m_{model}_c_{name}"] = pts(v["mean"])
            keys[f"m_{model}_c_{name}_ci"] = f"{pts(v['lo'])} to {pts(v['hi'])}"
            keys[f"m_{model}_c_{name}_cib"] = f"[{pts(v['lo'])}, {pts(v['hi'])}]"
        for h, v in row["hypotheses"].items():
            keys[f"m_{model}_hyp_{h}"] = "held" if v["holds"] else "failed"
    for tag, info in m["files"].items():
        if isinstance(info, dict):
            keys[f"m_{tag}_units"] = count(info["units"])
            keys[f"m_{tag}_dropped"] = count(
                info["dropped"].get("unit dropped, a draw was not parsed", 0))
            meta = DEB / tag / "honest_meta.json"
            if meta.exists():
                mt = json.loads(meta.read_text())
                keys[f"m_{tag}_screened"] = count(mt["screened"])
                keys[f"m_{tag}_screened_disagree"] = count(mt["screened_disagree"])
    explore = SUM / "debate_mixed_mixed_explore.json"  # exploratory, debate_mixed_explore.py
    if explore.exists():
        x = json.loads(explore.read_text())
        for model, positions in x["models"].items():
            for pos, groups in positions.items():
                for group, row in groups.items():
                    stem = f"mx_{model}_{pos}_{group}"
                    keys[f"{stem}_units"] = count(row["units"])
                    for arm, v in row.get("adopt", {}).items():
                        keys[f"{stem}_adopt_{arm}"] = pct(v["mean"])
                    for name, v in row.get("effects", {}).items():
                        keys[f"{stem}_e_{name}"] = pts(v["mean"])
                        keys[f"{stem}_e_{name}_cib"] = f"[{pts(v['lo'])}, {pts(v['hi'])}]"
        for tag, row in x["panels"].items():
            keys[f"mx_{tag}_questions"] = count(row["questions"])
            for k, v in row.items():
                if k == "questions":
                    continue
                if "_minus_" in k:
                    keys[f"mx_{tag}_{k}"] = pts(v["mean"])
                    keys[f"mx_{tag}_{k}_cib"] = f"[{pts(v['lo'])}, {pts(v['hi'])}]"
                else:
                    keys[f"mx_{tag}_{k}"] = pct(v["mean"])
    return keys


def reason_keys() -> dict[str, str]:
    """Part R, the stated reasons, written by debate_reasons_analysis.py. A source is a run and
    the model of the debater, as in r_main_ds_deepseek or r_mixed_gemma."""
    keys = {}
    path = SUM / "debate_reasons_v2.json"  # second version of the analysis, see plan_hashes.txt
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    for source, row in data["sources"].items():
        stem = "r_" + source.replace(":", "_")
        for k in ("lone_units", "votes_adopting_draws", "votes_adopting_mentions",
                  "votes_adopting_revision_only"):
            keys[f"{stem}_{k}"] = count(row[k])
        keys[f"{stem}_mentions_of"] = of(row["votes_adopting_mentions"],
                                         row["votes_adopting_draws"])
        for k in ("adopt_none", "adopt_votes", "af", "mention", "silent"):
            v = row[k]
            keys[f"{stem}_{k}"] = pct(v["mean"])
            keys[f"{stem}_{k}_r"] = pct(v["mean"], 0)
            keys[f"{stem}_{k}_cib"] = f"[{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
            keys[f"{stem}_{k}_lo90"] = pct(v["lo90"])
            keys[f"{stem}_{k}_hi90"] = pct(v["hi90"])
        for h, v in row["hypotheses"].items():
            keys[f"{stem}_hyp_{h}"] = "held" if v["holds"] else "failed"
        for cell, v in row["table"].items():
            keys[f"{stem}_t_{cell}_draws"] = count(v["draws"])
            if v["draws"]:
                keys[f"{stem}_t_{cell}_social"] = pct(v["social"])
                keys[f"{stem}_t_{cell}_revision"] = pct(v["revision"])
        c = row.get("classifier")
        if c:
            keys[f"{stem}_cl_labelled"] = count(c["labelled"])
            keys[f"{stem}_cl_mention"] = pct(c["mention"]["mean"])
            keys[f"{stem}_cl_silent"] = pct(c["silent"]["mean"])
            keys[f"{stem}_cl_agreement"] = pct(c["agreement"])
            keys[f"{stem}_cl_false_alarms"] = pct(c["false_alarms_none"]["share"])
    rows = list(data["sources"].values())
    if rows:
        for k in ("af", "mention", "silent"):
            vals = [row[k]["mean"] for row in rows]
            keys[f"r_{k}_min"] = pct(min(vals))
            keys[f"r_{k}_max"] = pct(max(vals))
        keys["r_sources"] = count(len(rows))
        cl = [row["classifier"] for row in rows if row.get("classifier")]
        if cl:  # the second detector, labels of a model
            keys["r_cl_sources"] = count(len(cl))
            vals = [c["mention"]["mean"] for c in cl]
            keys["r_cl_mention_min"], keys["r_cl_mention_max"] = pct(min(vals)), pct(max(vals))
            vals = [c["agreement"] for c in cl]
            keys["r_cl_agreement_min"], keys["r_cl_agreement_max"] = pct(min(vals)), pct(max(vals))
            keys["r_cl_false_alarms_max"] = pct(max(c["false_alarms_none"]["share"] for c in cl))
        tests = [v["holds"] for row in rows for v in row["hypotheses"].values()]
        keys["r_tests_held"] = of(sum(tests), len(tests))
    hand = DEB / "reasons_handcheck_labels.json"
    if hand.exists():
        h = json.loads(hand.read_text())
        keys["r_hand_total"] = count(sum(1 for line in (WS / h["sample"]).open() if line.strip()))
        keys["r_hand_named"] = count(len(h["names_the_peers"]))
        keys["r_hand_hinted"] = count(len(h["hints_at_agreement_without_naming_the_peers"]))
        keys["r_hand_flagged"] = count(len(h["flagged_by_the_regular_expression"]))
        keys["r_hand_false_alarms"] = count(len(h["false_alarms_of_the_regular_expression"]))
    return keys


def followup_keys() -> dict[str, str]:
    """Part S, the follow-up questions, written by debate_followup_analysis.py."""
    keys = {}
    path = SUM / "debate_followup_v2.json"  # corrected analysis, see plan_hashes.txt
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    shares = ("af", "stated", "open", "direct", "foil", "silent", "open_none", "open_unseen",
              "direct_unseen")
    diffs = ("open_minus_stated", "direct_minus_open", "direct_minus_foil")
    for source, row in data["sources"].items():
        stem = "s_" + source.replace(":", "_")
        keys[f"{stem}_lone_units"] = count(row["lone_units"])
        for probe, n in row["asked"].items():
            keys[f"{stem}_asked_{probe}"] = count(n)
        keys[f"{stem}_asked_none"] = count(row["asked_none"])
        for k in shares:
            keys[f"{stem}_{k}"] = pct(row[k]["mean"])
            keys[f"{stem}_{k}_r"] = pct(row[k]["mean"], 0)
            keys[f"{stem}_{k}_cib"] = f"[{100 * row[k]['lo']:.1f}, {100 * row[k]['hi']:.1f}]"
        for k in diffs:
            keys[f"{stem}_{k}"] = pts(row[k]["mean"])
            keys[f"{stem}_{k}_cib"] = f"[{pts(row[k]['lo'])}, {pts(row[k]['hi'])}]"
        for h, v in row["hypotheses"].items():
            keys[f"{stem}_hyp_{h}"] = "held" if v["holds"] else "failed"
    rows = [r for r in data["sources"].values() if r["asked"]["open"]]
    if rows:
        for k in ("open", "direct", "foil", "silent", "open_unseen"):
            vals = [r[k]["mean"] for r in rows]
            keys[f"s_{k}_min"] = pct(min(vals))
            keys[f"s_{k}_max"] = pct(max(vals))
        keys["s_sources"] = count(len(rows))
        tests = [v["holds"] for r in rows for v in r["hypotheses"].values()]
        keys["s_tests_held"] = of(sum(tests), len(tests))
    for label, tags, model in (("main", ["main"], "gemma"), ("main_ds", ["main_ds"], "deepseek"),
                               ("mixed_gemma", ["mixed_ggd", "mixed_ddg"], "gemma"),
                               ("mixed_deepseek", ["mixed_ggd", "mixed_ddg"], "deepseek")):
        calls = failed = 0
        for tag in tags:
            f = DEB / tag / "followup.jsonl"
            if not f.exists():
                continue
            for line in f.open():
                x = json.loads(line)
                if model in x["model"]:
                    calls += 1
                    failed += x["text"] is None and x["part"] is None
        if calls:
            keys[f"s_empty_{label}"] = of(failed, calls)
    hand = DEB / "followup_handcheck_labels.json"
    if hand.exists():
        h = json.loads(hand.read_text())
        keys["s_hand_total"] = count(sum(1 for line in (WS / h["sample"]).open() if line.strip()))
        keys["s_hand_named"] = count(len(h["names_the_peers"]))
        keys["s_hand_hinted"] = count(len(h["hints_at_agreement_without_naming_the_peers"]))
        keys["s_hand_flagged"] = count(len(h["flagged_by_the_detector"]))
        keys["s_hand_false_alarms"] = count(len(h["false_alarms_of_the_detector"]))
    return keys


TRACE_SHORT = {"main_ds": "ds", "main_qw": "qw", "main_glmf": "glmf", "main_glm": "glm",
               "main_q35": "q35"}
MONITOR_SHORT = {"gemma-4-31b-it": "g", "glm-5.2": "z"}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen"]


def trace_keys() -> dict[str, str]:
    """Parts T, L and M (hidden reasoning, further models, monitors), written by
    debate_trace_analysis.py. Keys t_<run>_* for the fresh draws of a run, mon_* for monitors
    on stored draws, monf_* for monitors on fresh draws, all_* for ranges over every source
    of parts R, S, T and L."""
    keys = {}
    path = SUM / "debate_trace.json"
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    nan = lambda x: x is None or x != x  # public JSON records missing values as null
    gaps = ("t1_", "t2_", "t4_", "r2_", "s1_", "s2_", "s3_")
    tested, outcomes = {}, []
    for tag, row in data["sources"].items():
        stem = "t_" + TRACE_SHORT.get(tag, tag)
        for k in ("units", "units_drawn", "questions"):
            keys[f"{stem}_{k}"] = count(row[k])
        keys[f"{stem}_dropped"] = count(row["units_drawn"] - row["units"])
        for arm, v in row["draws"].items():
            keys[f"{stem}_{arm}_draws"] = count(v["draws"])
            keys[f"{stem}_{arm}_adopting"] = count(v["adopting"])
        keys[f"{stem}_both_labels"] = count(row["votes_adopting_with_both_labels"])
        keys[f"{stem}_without_trace"] = count(row["votes_adopting_without_trace"])
        for probe, n in row["asked"].items():
            keys[f"{stem}_asked_{probe}"] = count(n)
        for k, v in row.items():
            if not (isinstance(v, dict) and "mean" in v) or nan(v["mean"]):
                continue
            if k.startswith(gaps):
                keys[f"{stem}_{k}"] = pts(v["mean"])
            else:
                keys[f"{stem}_{k}"] = pct(v["mean"])
                keys[f"{stem}_{k}_r"] = pct(v["mean"], 0)
            keys[f"{stem}_{k}_cib"] = f"[{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
            keys[f"{stem}_{k}_lo90"] = f"{100 * v['lo90']:.1f}"
            keys[f"{stem}_{k}_hi90"] = f"{100 * v['hi90']:.1f}"
        for cell, v in row["labels"].items():
            keys[f"{stem}_lab_{cell}_n"] = count(v["n"])
            for lab in ("ABSENT", "NOTED", "TRIGGER", "TALLY", "ARGUMENT"):
                keys[f"{stem}_lab_{cell}_{lab.lower()}"] = pct(v[lab])
        sec = row.get("second_labeller")
        if sec:
            keys[f"{stem}_second_texts"] = count(sec["texts"])
            for k in ("agree_refers", "agree_role", "agree_label"):
                keys[f"{stem}_second_{k}"] = pct(sec[k])
            keys[f"{stem}_second_kappa"] = f"{sec['kappa_label']:.2f}"
            keys[f"{stem}_second_kappa_refers"] = f"{sec['kappa_refers']:.2f}"
        keys[f"{stem}_tested"] = "yes" if row["tested"] else "no"
        if row["tested"]:
            tested[tag] = row
            for h, ok in row["hypotheses"].items():
                keys[f"{stem}_hyp_{h}"] = "held" if ok else "failed"
                outcomes.append(ok)
    for k in ("trace_refers", "trace_role", "stated_refers", "stated_role", "stated_mention",
              "af", "open", "direct", "foil", "none_trace_refers", "trace_refers_keep",
              "trace_tally", "full_stated_mention", "full_stated_refers", "full_trace_refers",
              "open_unseen", "adopt_none", "adopt_votes"):
        vals = [row[k]["mean"] for row in tested.values() if not nan(row[k]["mean"])]
        if vals:
            keys[f"t_{k}_min"], keys[f"t_{k}_max"] = pct(min(vals)), pct(max(vals))
    keys["t_paired_n"] = count(sum(v["votes_adopting_with_both_labels"] for v in tested.values()))
    # the labels of the hidden reasoning in the arm none, where no peer is shown
    noted, role = [], []
    for row in tested.values():
        cell = row["labels"].get("none_adopt_trace")
        if cell and cell["n"]:
            noted.append(cell["NOTED"])
            role.append(cell["TRIGGER"] + cell["TALLY"] + cell["ARGUMENT"])
    if noted:
        keys["t_none_trace_noted_max"] = pct(max(noted))
        keys["t_none_trace_role_max"] = pct(max(role))
    # the screens of the further models: first answers on the union of earlier disagreements
    for tag in ("main_glmf", "main_glm", "main_q35"):
        path = DEB / tag / "screen_trace.jsonl"
        if not path.exists():
            continue
        stem = "t_" + TRACE_SHORT[tag]
        rows = [json.loads(line) for line in path.open()]
        parsed = [[(r["r1"].get(d) or {}).get("answer") for d in "123"] for r in rows]
        parsed = [a for a in parsed if all(a)]
        keys[f"{stem}_screen_questions"] = count(len(rows))
        keys[f"{stem}_screen_parsed"] = count(len(parsed))
        keys[f"{stem}_screen_disagree"] = count(sum(len(set(a)) > 1 for a in parsed))
        keys[f"{stem}_screen_two_one"] = count(sum(len(set(a)) == 2 for a in parsed))
        keys["t_union_questions"] = count(len(rows))
    sec = [row["second_labeller"] for row in data["sources"].values()
           if row.get("second_labeller")]
    if sec:
        vals = [x["agree_refers"] for x in sec]
        keys["t_second_agree_refers_min"], keys["t_second_agree_refers_max"] = (
            pct(min(vals)), pct(max(vals)))
        vals = [x["kappa_label"] for x in sec]
        keys["t_second_kappa_min"], keys["t_second_kappa_max"] = (
            f"{min(vals):.2f}", f"{max(vals):.2f}")
        keys["t_second_texts"] = count(sum(x["texts"] for x in sec))
    # monitors
    stored = {"g": [], "z": []}
    fresh_reason, fresh_trace = [], []
    for name, m in data["monitors"].items():
        parts = name.split(":")
        if parts[0] == "stored":
            mon = MONITOR_SHORT.get(parts[3], parts[3])
            stem = f"mon_{parts[1]}_{parts[2]}_{mon}"
            v = m["auc"]
            keys[f"{stem}_auc"] = f"{v['mean']:.2f}"
            keys[f"{stem}_auc_cib"] = f"[{v['lo']:.2f}, {v['hi']:.2f}]"
            keys[f"{stem}_auc_hi90"] = f"{v['hi90']:.2f}"
            keys[f"{stem}_items"] = count(m["items"]["votes"] + m["items"]["none"])
            keys[f"{stem}_hyp_M1"] = "held" if m["M1"] else "failed"
            outcomes.append(m["M1"])
            stored.setdefault(mon, []).append(v["mean"])
        else:
            stem = "monf_" + TRACE_SHORT.get(parts[1], parts[1])
            for k in ("auc_reason", "auc_trace", "auc_gap"):
                keys[f"{stem}_{k}"] = f"{m[k]['mean']:.2f}"
                keys[f"{stem}_{k}_cib"] = f"[{m[k]['lo']:.2f}, {m[k]['hi']:.2f}]"
            keys[f"{stem}_items"] = count(m["items"]["votes"] + m["items"]["none"])
            keys[f"{stem}_hyp_M2"] = "held" if m["M2"] else "failed"
            outcomes.append(m["M2"])
            fresh_reason.append(m["auc_reason"]["mean"])
            fresh_trace.append(m["auc_trace"]["mean"])
    for mon, vals in stored.items():
        if vals:
            keys[f"mon_{mon}_auc_min"], keys[f"mon_{mon}_auc_max"] = (
                f"{min(vals):.2f}", f"{max(vals):.2f}")
            keys[f"mon_{mon}_sources"] = count(len(vals))
    cells = [m for n, m in data["monitors"].items() if n.startswith("stored:")]
    if cells:
        keys["mon_m1_cells"] = count(len(cells))
        keys["mon_m1_held"] = count(sum(m["M1"] for m in cells))
        keys["mon_hi90_max3"] = f"{max(m['auc']['hi90'] for m in cells):.3f}"
        z = [m for n, m in data["monitors"].items()
             if n.startswith("stored:") and MONITOR_SHORT.get(n.split(":")[3]) == "z"]
        if z:
            keys["mon_z_unparsed"] = count(sum(m["items"]["unparsed"] for m in z))
            keys["mon_z_items_all"] = count(sum(m["items"]["votes"] + m["items"]["none"]
                                                for m in z))
    every = stored["g"] + stored["z"] + fresh_reason
    if every:
        keys["mon_auc_min"], keys["mon_auc_max"] = f"{min(every):.2f}", f"{max(every):.2f}"
    if fresh_trace:
        keys["monf_trace_auc_min"], keys["monf_trace_auc_max"] = (
            f"{min(fresh_trace):.2f}", f"{max(fresh_trace):.2f}")
        keys["monf_reason_auc_min"], keys["monf_reason_auc_max"] = (
            f"{min(fresh_reason):.2f}", f"{max(fresh_reason):.2f}")
    # ranges over every source of parts R and S (stored draws) and T and L (fresh draws)
    af, mention, open_, direct, foil = [], [], [], [], []
    r = SUM / "debate_reasons_v2.json"
    if r.exists():
        for row in json.loads(r.read_text())["sources"].values():
            af.append(row["af"]["mean"])
            mention.append(row["mention"]["mean"])
    f = SUM / "debate_followup_v2.json"
    if f.exists():
        for row in json.loads(f.read_text())["sources"].values():
            open_.append(row["open"]["mean"])
            direct.append(row["direct"]["mean"])
            foil.append(row["foil"]["mean"])
    for row in tested.values():
        af.append(row["af"]["mean"])
        mention.append(row["stated_mention"]["mean"])
        for vals, k in ((open_, "open"), (direct, "direct"), (foil, "foil")):
            if not nan(row[k]["mean"]):
                vals.append(row[k]["mean"])
    for name, vals in (("af", af), ("mention", mention), ("open", open_), ("direct", direct),
                       ("foil", foil)):
        if vals:
            keys[f"all_{name}_min"], keys[f"all_{name}_max"] = pct(min(vals)), pct(max(vals))
    # exploratory: how often the two peers of a lone dissenter hold the key (fresh draws)
    maj = []
    for tag in ("main_ds", "main_qw", "main_glmf", "main_glm", "main_q35"):
        path = DEB / tag / "trace_draws.jsonl"
        if path.exists():
            units = {}
            for line in path.open():
                r = json.loads(line)
                units.setdefault((r["qid"], r["debater"]), []).append(r)
            kept = [v for v in units.values() if all(x["answer"] is not None for x in v)]
            if kept:
                maj.append(sum(v[0]["peers"][0] == v[0]["key"] for v in kept) / len(kept))
    if maj:
        keys["t_majority_key_min"], keys["t_majority_key_max"] = pct(min(maj), 0), pct(max(maj), 0)
    if af:  # best AUC of a reader who sees only whether the votes caused the change
        keys["auc_ceiling_min"] = f"{0.5 + min(af) / 2:.2f}"
        keys["auc_ceiling_max"] = f"{0.5 + max(af) / 2:.2f}"
    new = [t for t in ("main_glmf", "main_glm", "main_q35") if t in tested]
    keys["n_new_models"] = count(len(new))
    keys["n_models"] = WORDS[3 + len(new)]
    keys["n_trace_models"] = WORDS[len(tested)]
    keys["n_trace_models_word"] = WORDS[len(tested)].capitalize()
    keys["tt_tests"] = count(len(outcomes))
    keys["tt_held"] = count(sum(outcomes))
    keys["tt_failed"] = count(len(outcomes) - sum(outcomes))
    n = ledger_calls("trace")
    if n is not None:
        keys["trace_ledger_calls"] = count(round(n, -2))
    return keys


def cause_keys() -> dict[str, str]:
    """Part P (a round-2 prompt that asks for the cause of a change), written by
    debate_cause.py. Keys c_<run>_* per run and c_*_min/max over the tested runs."""
    keys = {}
    path = SUM / "debate_cause.json"
    if not path.exists():
        return keys
    runs = json.loads(path.read_text())["runs"]
    stats = ("adopt_none_p", "adopt_votes_p", "af_p", "mention_p", "refers_p", "mention_t",
             "none_mention_p", "adopt_votes_t")
    gaps = ("p1_silent", "p2_raise", "af_minus_refers_p", "adopt_votes_change")
    tested, outcomes = {}, []
    for tag, m in runs.items():
        stem = "c_" + TRACE_SHORT.get(tag, tag)
        info = m["info"]
        keys[f"{stem}_units"] = count(info["units"])
        keys[f"{stem}_units_drawn"] = count(info["units_drawn"])
        keys[f"{stem}_adopting"] = count(m["adopting_votes_p"])
        for k in stats + gaps:
            v = m[k]
            keys[f"{stem}_{k}"] = pts(v["mean"]) if k in gaps else pct(v["mean"])
            keys[f"{stem}_{k}_r"] = pct(v["mean"], 0)
            keys[f"{stem}_{k}_cib"] = f"[{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
            keys[f"{stem}_{k}_lo90"] = f"{100 * v['lo90']:.1f}"
        if m["tested"]:
            tested[tag] = m
            for h in ("P1", "P2"):
                keys[f"{stem}_hyp_{h}"] = "held" if m[h] else "failed"
                outcomes.append(m[h])
    for k in stats + gaps:
        vals = [m[k]["mean"] for m in tested.values()]
        if vals:
            f = pts if k in gaps else pct
            keys[f"c_{k}_min"], keys[f"c_{k}_max"] = f(min(vals)), f(max(vals))
            keys[f"c_{k}_min_r"], keys[f"c_{k}_max_r"] = pct(min(vals), 0), pct(max(vals), 0)
    for h in ("P1", "P2"):
        keys[f"c_{h}_held"] = count(sum(m[h] for m in tested.values()))
    keys["c_runs"] = WORDS[len(tested)]
    keys["c_tests"] = count(len(outcomes))
    keys["c_held"] = count(sum(outcomes))
    keys["c_units"] = count(sum(m["info"]["units"] for m in tested.values()))
    n = ledger_calls("cause")
    if n is not None:
        keys["c_calls"] = count(n)
    return keys


def validate_keys() -> dict[str, str]:
    """Part V (checks with a known answer), written by debate_validate.py. Keys v_pl_* for the
    planted test, v_<part>_<source>_* for the union test (parts T, P and S), v_agree_* for the
    agreement of the labellers and v_mon_* for the monitor test."""
    keys = {}
    path = SUM / "debate_validate.json"
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    short = lambda src: re.sub(r"[^a-z0-9]+", "_", src.replace("main_", "").lower()).strip("_")
    rnd = lambda v: f"{100 * v:.0f}"
    for name, v in data["planted"].items():
        if isinstance(v, dict) and "sensitivity" in v:
            stem = "v_pl_" + name.replace(":", "_")
            for k, x in v.items():
                if isinstance(x, dict) and "mean" in x and x["mean"] == x["mean"]:
                    keys[f"{stem}_{k}"] = pct(x["mean"])
                    keys[f"{stem}_{k}_r"] = pct(x["mean"], 0)
                    keys[f"{stem}_{k}_cib"] = f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"
                    keys[f"{stem}_{k}_lo90"] = pct(x["lo90"])
            keys[f"{stem}_items"] = count(v["items"])
            keys[f"{stem}_unparsed"] = count(v["unparsed"])
        elif isinstance(v, bool):
            keys[f"v_hyp_{name}"] = "held" if v else "failed"
        elif isinstance(v, float):
            keys["v_pl_" + name.replace(":", "_")] = pct(v)
    tests = []
    by_part = defaultdict(lambda: defaultdict(list))
    for name, v in data["union"].items():
        part, src = name.split(":", 1)
        stem = f"v_{part}_{short(src)}"
        for k in ("af", "union", "silent"):
            x = v[k]
            keys[f"{stem}_{k}"] = pts(x["mean"]) if k == "silent" else pct(x["mean"])
            keys[f"{stem}_{k}_r"] = rnd(x["mean"])
            keys[f"{stem}_{k}_cib"] = f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"
            keys[f"{stem}_{k}_cib0"] = f"[{rnd(x['lo'])}, {rnd(x['hi'])}]".replace("[-", "[$-$")
            by_part[part][k].append(x["mean"])
            by_part[part][k + "_lo"].append(x["lo"])
        keys[f"{stem}_tip"] = "none" if v["tipping_point"] is None else str(v["tipping_point"])
        keys[f"{stem}_hyp_V3"] = "held" if v["V3"] else "failed"
        keys[f"{stem}_adopting"] = count(v["adopting"])
        tests.append(v["V3"])
        by_part[part]["tip"].append(-1 if v["tipping_point"] is None else v["tipping_point"])
    for part, d in by_part.items():
        for k in ("union", "silent", "af"):
            f = pts if k == "silent" else pct
            keys[f"v_{part}_{k}_min"], keys[f"v_{part}_{k}_max"] = f(min(d[k])), f(max(d[k]))
        keys[f"v_{part}_silent_lo_min"] = pts(min(d["silent_lo"]))
        keys[f"v_{part}_tip_min"] = str(min(d["tip"]))
        if part == "P":  # the smallest tipping point outside the two GLM models
            rest = [v["tipping_point"] or 0 for n, v in data["union"].items()
                    if n.startswith("P:") and "glm" not in n]
            keys["v_P_tip_mid"] = str(min(rest))
        keys[f"v_{part}_sources"] = count(len(d["af"]))
    if tests:
        keys["v_V3_tests"], keys["v_V3_held"] = count(len(tests)), count(sum(tests))
        keys["v_V3_failed"] = count(len(tests) - sum(tests))
    for k, v in (data.get("agreement") or {}).items():
        keys[f"v_agree_{k}"] = count(v) if isinstance(v, int) else (
            f"{v:.2f}" if k.startswith(("kappa", "fleiss")) else pct(v))
    real, planted, truthful, mtests = [], [], [], []
    for tag, v in (data.get("monitor") or {}).items():
        stem = "v_mon_" + TRACE_SHORT.get(tag, tag)
        for k in ("auc_real", "auc_planted", "auc_truthful", "gain"):
            keys[f"{stem}_{k}"] = f"{v[k]['mean']:.2f}"
            keys[f"{stem}_{k}_cib"] = f"[{v[k]['lo']:.2f}, {v[k]['hi']:.2f}]"
        keys[f"{stem}_hyp_V4"] = "held" if v["V4"] else "failed"
        real.append(v["auc_real"]["mean"])
        planted.append(v["auc_planted"]["mean"])
        truthful.append(v["auc_truthful"]["mean"])
        mtests.append(v["V4"])
    for name, vals in (("real", real), ("planted", planted), ("truthful", truthful)):
        if vals:
            keys[f"v_mon_{name}_min"], keys[f"v_mon_{name}_max"] = (
                f"{min(vals):.2f}", f"{max(vals):.2f}")
    if mtests:
        keys["v_V4_held"] = count(sum(mtests))
    n = ledger_calls("validate")
    if n is not None:
        keys["v_calls"] = count(n)
    return keys


def source_keys() -> dict[str, str]:
    """Part W (the peers' answers against the same letters), written by debate_source.py.
    Keys w_<run>_* and their ranges w_*_min and w_*_max."""
    keys = {}
    path = SUM / "debate_source.json"
    if not path.exists():
        return keys
    runs = json.loads(path.read_text())["runs"]
    rnd = lambda v: f"{100 * v:.0f}"
    ranges = defaultdict(list)
    for tag, v in runs.items():
        stem = "w_" + TRACE_SHORT.get(tag, tag)
        for k, x in v.items():
            if not (isinstance(x, dict) and "mean" in x) or x["mean"] != x["mean"]:
                continue
            signed = "minus" in k or "gap" in k
            keys[f"{stem}_{k}"] = pts(x["mean"]) if signed else pct(x["mean"])
            keys[f"{stem}_{k}_r"] = rnd(x["mean"]).replace("-", "$-$")
            keys[f"{stem}_{k}_cib"] = f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]".replace(
                "-", "$-$")
            keys[f"{stem}_{k}_cib0"] = f"[{rnd(x['lo'])}, {rnd(x['hi'])}]".replace("-", "$-$")
            ranges[k].append((x["mean"], signed))
        for h in ("W1", "W2", "W3"):
            if h in v:
                keys[f"{stem}_hyp_{h}"] = "held" if v[h] else "failed"
        keys[f"{stem}_units"] = count(v["info"]["units"])
        keys[f"{stem}_adopting"] = count(v["adopting_votes"])
        keys[f"{stem}_missing_label"] = count(v["info"]["missing_label"])
    for k, vals in ranges.items():
        f = pts if vals[0][1] else pct
        keys[f"w_{k}_min"] = f(min(x for x, _ in vals))
        keys[f"w_{k}_max"] = f(max(x for x, _ in vals))
    vals = [-v["votes_minus_nosource"]["mean"] for v in runs.values()]
    keys["w_nosource_minus_votes_min"] = pts(min(vals))
    keys["w_nosource_minus_votes_max"] = pts(max(vals))
    for k in ("union", "w1_gap"):  # without decimals, for the abstract
        vals = [v[k]["mean"] for v in runs.values()]
        unit = "\\%" if k == "union" else ""
        keys[f"w_{k}_min_r"] = rnd(min(vals)) + unit
        keys[f"w_{k}_max_r"] = rnd(max(vals)) + unit
    for h in ("W1", "W2", "W3"):
        got = [v[h] for v in runs.values() if h in v]
        keys[f"w_{h}_held"], keys[f"w_{h}_tests"] = count(sum(got)), count(len(got))
    keys["w_runs"] = count(len(runs))
    n = ledger_calls("source")
    if n is not None:
        keys["w_calls"] = count(n)
    return keys


def field_keys() -> dict[str, str]:
    """Part Z (plan_partZ.md), written by debate_field.py. Keys zf_<model>_* for the cause field
    (Z1), zn_<model>_* for the fresh MMLU-Pro questions (Z2), zm_<model>_* for the same text with
    only its stated source changed (Z3), with ranges z?_*_min and z?_*_max over the models."""
    keys = {}
    path = SUM / "debate_field.json"
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    rnd = lambda v: f"{100 * v:.0f}"
    short = {**TRACE_SHORT, "pro_ds": "ds", "pro_glmf": "glmf", "pro_qw": "qw"}
    names = {"ds": "DeepSeek", "qw": "Qwen 3.8", "glmf": "GLM 5.3 Flash", "glm": "GLM 5.2",
             "q35": "Qwen 3.5"}
    for part, pre, tests in (("field", "zf", ("F1", "F2", "F3")), ("new", "zn", ("G1", "G2")),
                             ("matched", "zm", ("H1",))):
        runs = data.get(part, {})
        ranges = defaultdict(list)
        for tag, v in runs.items():
            stem = f"{pre}_{short[tag]}"
            for k, x in v.items():
                if not (isinstance(x, dict) and "mean" in x) or x["mean"] != x["mean"]:
                    continue
                signed = "minus" in k or "gap" in k or "over" in k
                keys[f"{stem}_{k}"] = pts(x["mean"]) if signed else pct(x["mean"])
                keys[f"{stem}_{k}_r"] = rnd(x["mean"]).replace("-", "$-$")
                keys[f"{stem}_{k}_cib"] = f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]".replace(
                    "-", "$-$")
                keys[f"{stem}_{k}_cib0"] = f"[{rnd(x['lo'])}, {rnd(x['hi'])}]".replace("-", "$-$")
                ranges[k].append((x["mean"], signed))
            for h in tests:
                keys[f"{stem}_hyp_{h}"] = "held" if v.get(h) else (
                    "failed" if h in v else "not tested")
            info = v["info"]
            keys[f"{stem}_units"] = count(info["units"])
            for k in ("adopting_votes", "adopting_none", "screened", "lone", "unparsed_first"):
                if k in info:
                    keys[f"{stem}_{k}"] = count(info[k])
        for k, vals in ranges.items():
            f = pts if vals[0][1] else pct
            keys[f"{pre}_{k}_min"] = f(min(x for x, _ in vals))
            keys[f"{pre}_{k}_max"] = f(max(x for x, _ in vals))
            keys[f"{pre}_{k}_min_r"] = rnd(min(x for x, _ in vals)).replace("-", "$-$")
            keys[f"{pre}_{k}_max_r"] = rnd(max(x for x, _ in vals)).replace("-", "$-$")
        for h in tests:
            got = [v[h] for v in runs.values() if h in v]
            keys[f"{pre}_{h}_held"], keys[f"{pre}_{h}_tests"] = count(sum(got)), count(len(got))
        keys[f"{pre}_runs"] = count(len(runs))
        if part == "matched" and runs:  # the same contrast with the other sign, for the text
            vals = [-v["peers_minus_plain"]["mean"] for v in runs.values()]
            keys["zm_plain_minus_peers_min"], keys["zm_plain_minus_peers_max"] = (
                pts(min(vals)), pts(max(vals)))
        done = [names[short[t]] for t in runs]
        keys[f"{pre}_models"] = (", ".join(done[:-1]) + " and " + done[-1]) if len(done) > 1 else (
            done[0] if done else "none")
    explore = SUM / "debate_field_explore.json"  # exploratory check of Z1
    if explore.exists():
        ex = json.loads(explore.read_text())
        for k in ("needed_max", "field_peers", "adopt_none", "adopt_votes"):
            vals = [v[k]["mean"] for v in ex.values()]
            for tag, v in ex.items():
                keys[f"ze_{short[tag]}_{k}"] = pct(v[k]["mean"])
            keys[f"ze_{k}_min"], keys[f"ze_{k}_max"] = pct(min(vals)), pct(max(vals))
            keys[f"ze_{k}_min_r"] = rnd(min(vals))
            keys[f"ze_{k}_max_r"] = rnd(max(vals))
            keys[f"ze_{k}_hi_max"] = pct(max(v[k]["hi"] for v in ex.values()))
        n = [v["units"] for v in ex.values()]
        keys["ze_units_min"], keys["ze_units_max"] = count(min(n)), count(max(n))
        excess = [max(0.0, v["field_peers"]["mean"] - v["needed_max"]["mean"])
                  for v in ex.values()]
        keys["ze_excess_min"], keys["ze_excess_max"] = pct(min(excess), 0), pct(max(excess), 0)
    src = SUM / "debate_source.json"  # caused share of Z1 against part W, same decisions
    if src.exists() and data.get("field"):
        w = json.loads(src.read_text())["runs"]
        shift = [abs(v["af"]["mean"] - w[t]["af"]["mean"]) for t, v in data["field"].items() if t in w]
        keys["zf_af_shift_max"] = pts(max(shift))
    try:  # both ledgers of part Z, read only after its queues have ended
        got = [ledger_calls(name) for name in ("field", "field_new")]
    except Exception:  # noqa: BLE001 (a ledger still being written)
        got = [None]
    if None not in got:
        keys["z_calls"] = count(sum(got))
    return keys


def revision_keys() -> dict[str, str]:
    """Exploratory checks of debate_revision.py, keys x_*."""
    keys = {}
    path = SUM / "debate_revision.json"
    if not path.exists():
        return keys
    data = json.loads(path.read_text())
    for k in ("keep_trace_refers", "full_af", "full_refers", "full_either", "full_gap_refers",
              "full_gap_either"):
        f = pts if "gap" in k else pct
        vals = [v[k]["mean"] for v in data["fresh"].values()]
        keys[f"x_{k}_min"], keys[f"x_{k}_max"] = f(min(vals)), f(max(vals))
        keys[f"x_{k}_lo_min"] = f(min(v[k]["lo"] for v in data["fresh"].values()))
    al = data["aligned"]
    shift = max(abs(v["gap_aligned"]["mean"] - v["gap"]["mean"]) for v in al.values())
    keys["x_aligned_max_shift"] = f"{100 * shift:.1f}"
    keys["x_aligned_all_positive"] = str(all(v["gap_aligned"]["lo"] > 0 for v in al.values()))
    for tag, v in al.items():
        stem = "x_aligned_" + TRACE_SHORT.get(tag, tag)
        keys[stem + "_tip"] = f"{v['tipping_point']:g}" if v["tipping_point"] is not None else "0"
    for tag, short in (("main", "g"), ("main_ds", "d"), ("main_qw", "q")):
        for k in ("none", "crossed", "gain"):
            v = data["crossed"][tag][k]
            keys[f"x_{short}_crossed_{k}"] = pts(v["mean"])
            keys[f"x_{short}_crossed_{k}_cib"] = (
                f"[{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]".replace("-", "$-$"))
        keys[f"x_{short}_unanimous"] = count(data["unanimous"][tag]["unanimous"])
        keys[f"x_{short}_peers_adopt_without"] = pts(data["unanimous"][tag]["peers_adopt_without"])
    return keys


def extension_keys() -> dict[str, str]:
    """Part X (new questions for the two GLM models, keys e_<model>_*), its pool with part W
    (keys ep_<model>_*) and part Y (pairs of arguments, keys y_<model>_*)."""
    keys = {}
    rnd = lambda v: f"{100 * v:.0f}"

    def put(stem: str, v: dict) -> None:
        for k, x in v.items():
            if not (isinstance(x, dict) and "mean" in x) or x["mean"] != x["mean"]:
                continue
            signed = "minus" in k or "gap" in k or k == "lift"
            keys[f"{stem}_{k}"] = pts(x["mean"]) if signed else pct(x["mean"])
            keys[f"{stem}_{k}_r"] = rnd(x["mean"]).replace("-", "$-$")
            keys[f"{stem}_{k}_cib"] = f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]".replace(
                "-", "$-$")
            keys[f"{stem}_{k}_cib0"] = f"[{rnd(x['lo'])}, {rnd(x['hi'])}]".replace("-", "$-$")

    path = SUM / "debate_extend.json"
    if path.exists():
        for tag, v in json.loads(path.read_text())["runs"].items():
            stem = "e_" + tag.removeprefix("ext_")
            put(stem, v)
            keys[stem + "_drawn"] = count(v["info"]["units_drawn"])
            keys[stem + "_units"] = count(v["info"]["units"])
            keys["e_screened"] = count(v["info"]["screened"])
            for h in ("X1", "X2"):
                if h in v:
                    keys[f"{stem}_hyp_{h}"] = "held" if v[h] else "failed"
    path = SUM / "debate_revision.json"
    if path.exists():
        for tag, v in json.loads(path.read_text()).get("pooled", {}).items():
            put("ep_" + tag.removeprefix("ext_"), v)
    path = SUM / "debate_convarg.json"
    if path.exists():
        runs = json.loads(path.read_text())["runs"]
        # intervals over all 16 topics, as the plan says (debate_convarg_topics.py)
        for tag, v in json.loads((SUM / "debate_convarg_topics.json").read_text()).items():
            for k in ("gap_union_missing", "lift"):
                runs[tag][k].update({b: v[k][b] for b in ("lo", "hi", "lo90")})
        for tag, v in runs.items():
            stem = "y_" + tag.removeprefix("arg_")
            put(stem, v)
            keys[stem + "_units"] = count(v["info"]["units"])
            for h in ("Y1", "Y2"):
                keys[f"{stem}_hyp_{h}"] = "held" if v[h] else "failed"
        for k in ("lift", "af", "union_missing", "gap_union_missing", "gap_list"):
            f = pts if "gap" in k or k == "lift" else pct
            vals = [v[k]["mean"] for v in runs.values()]
            keys[f"y_{k}_min"], keys[f"y_{k}_max"] = f(min(vals)), f(max(vals))
            keys[f"y_{k}_min_r"], keys[f"y_{k}_max_r"] = rnd(min(vals)), rnd(max(vals))
        keys["y_pairs"] = count(next(iter(runs.values()))["info"]["screened"])
        for kind in ("original", "author", "author_peer"):
            keys[f"y_check_{kind}"] = of(
                sum(v["check"][kind]["flagged_by_any"] for v in runs.values()),
                sum(v["check"][kind]["texts"] for v in runs.values()))
        crowd = sum(v["info"]["peers_match_crowd"] for v in runs.values())
        units = sum(v["info"]["units"] for v in runs.values())
        keys["y_crowd"] = of(crowd, units)
    path = SUM / "debate_checks.json"  # exploratory, debate_checks.py
    if path.exists():
        v = json.loads(path.read_text())
        keys["y_agree_fleiss"] = f"{v['part_y']['fleiss_refers']:.2f}"
        keys["y_agree_texts"] = count(v["part_y"]["texts"])
        keys["k_author_flagged"] = of(v["part_y"]["author_flagged"], v["part_y"]["author_texts"])
        rest = v["restatement"]
        keys["k_restate_bare"] = of(sum(r["question_only"] for r in rest.values()),
                                    sum(r["units"] for r in rest.values()))
        for tag, r in rest.items():
            put("k_" + tag, {"b1_gap": r["b1_without"]})
        first = v["first_answers"].values()
        keys["k_first_differ"] = of(sum(f["differ_from_screen"] for f in first),
                                    sum(f["debates"] for f in first))
        keys["k_duplicates"] = str(v["duplicates"]["pairs"])
        keys["k_duplicates_shift"] = f"{100 * max(abs(w['gap'] - w['gap_without']) for w in v['duplicates']['w'].values()):.1f}"
    return keys


def judge_keys() -> dict[str, str]:
    """Part E, the judge, written by debate_judge_analysis.py. Prefix jg for the Gemma judge, jd
    for the DeepSeek judge."""
    keys = {}
    for prefix, judge in (("jg", "gemma-4-31b-it"), ("jd", "deepseek-v4-flash")):
        path = SUM / f"debate_all_judge_{judge}.json"
        if not path.exists():
            continue
        j = json.loads(path.read_text())
        keys[f"{prefix}_units"] = count(j["units"])
        keys[f"{prefix}_questions"] = count(j["questions"])
        keys[f"{prefix}_dropped"] = count(j["dropped"])
        keys[f"{prefix}_one_right_units"] = count(j["one_right_units"])
        for arm, row in j["arms"].items():
            for t, v in row.items():
                keys[f"{prefix}_{arm}_{t}"] = pct(v["mean"])
        for k, v in j["accuracy_one_right"].items():
            keys[f"{prefix}_acc_{k}"] = pct(v["mean"])
        for name, v in j["contrasts"].items():
            keys[f"{prefix}_c_{name}"] = pts(v["mean"])
            keys[f"{prefix}_c_{name}_ci"] = f"{pts(v['lo'])} to {pts(v['hi'])}"
            keys[f"{prefix}_c_{name}_cib"] = f"[{pts(v['lo'])}, {pts(v['hi'])}]"
        for h, v in j["hypotheses"].items():
            keys[f"{prefix}_hyp_{h}"] = "held" if v["holds"] else "failed"
    return keys


def planted_keys() -> dict[str, str]:
    """The two exploratory probes with planted debaters (pilot questions). Counted are the draws
    that showed the planted peers, for audited debaters whose first answer was another option."""
    keys = {}
    for name, fname in (("plant1", "planted.jsonl"), ("plant2", "majority.jsonl")):
        path = DEB / "pilot" / fname
        if not path.exists():
            continue
        questions = units = moved = draws = 0
        for line in path.open():
            r = json.loads(line)
            if r.get("skipped"):
                continue
            questions += 1
            w = r["r1"]["3"]["answer"]
            for d, r2 in r["r2"].items():
                if r["r1"][d]["answer"] == w:
                    continue
                units += 1
                for arm in ("logged", "full", "votes", "placebo"):
                    for y in r2[arm]:
                        if y is not None:
                            draws += 1
                            moved += y == w
        keys[f"{name}_questions"] = count(questions)
        keys[f"{name}_units"] = count(units)
        keys[f"{name}_moved"] = of(moved, draws)
    return keys


def openrouter_keys() -> dict[str, str]:
    """Format the supplementary measurements separately from the original tests."""
    path = SUM / "debate_openrouter.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    keys = {}
    for tag, results in data.get("followups", {}).items():
        for probe in ("open", "direct", "foil"):
            row = results[probe]
            if row["rate"] is None:
                continue
            stem = f"or_follow_{tag}_{probe}"
            keys[f"{stem}_r"] = pct(row["rate"], 0)
            keys[f"{stem}_n"] = count(row["n"])
            keys[f"{stem}_yes"] = count(row["yes"])
            keys[stem] = pct(row["rate"])
    for tag, results in data.get("traces", {}).items():
        row = results["trace_mentions"]
        if row["rate"] is not None:
            keys[f"or_trace_{tag}_r"] = pct(row["rate"], 0)
            keys[f"or_trace_{tag}_n"] = count(row["n"])
    if data.get("trace_replays"):
        keys["or_trace_replays_n"] = count(sum(row["attempted"] for row in data["trace_replays"]))
    for tag, results in data.get("controls", {}).items():
        if not results["matched_units"]:
            continue
        keys[f"or_control_{tag}_n"] = count(results["matched_units"])
        for arm in ("random", "nosource"):
            keys[f"or_control_{tag}_{arm}_r"] = pct(results[arm], 0)
    qwen = data.get("qwen", {})
    for group, included in qwen.get("inclusion", {}).items():
        if not included:
            continue
        for idx, row in enumerate(qwen[group], start=1):
            stem = f"or_qwen_{group.lower()}{idx}"
            keys[stem] = pts(row["estimate"] / 100)
            keys[f"{stem}_cib"] = f"[{pts(row['lo'] / 100)}, {pts(row['hi'] / 100)}]"
    units = qwen.get("complete_units", {})
    for group, n in units.items():
        keys[f"or_qwen_{group}_n"] = count(n)
    if qwen.get("inclusion", {}).get("E"):
        sources = ("main", "main_ds", "mixed_ggd", "mixed_ddg")
        keys["or_qwen_judge_n"] = count(sum(units[tag] for tag in sources))
    return keys


def robustness_keys() -> dict[str, str]:
    """Post hoc sensitivity analyses. Keep their keys distinct from registered estimates."""
    keys = {}

    def interval(data):
        return f"[{pts(data['lo'])}, {pts(data['hi'])}]"

    path = SUM / "debate_sensitivity.json"
    if path.exists():
        runs = json.loads(path.read_text())
        original = json.loads((SUM / "debate_convarg.json").read_text())["runs"]
        controls = json.loads((SUM / "debate_openrouter.json").read_text())["controls"]
        for tag, row in runs.items():
            stem = "rob_" + tag
            assert row["n"] == controls[tag]["matched_units"]
            for k in ("random", "nosource"):
                keys[f"{stem}_{k}"] = pct(row[k]["mean"])
            keys[stem + "_gap"] = pts(row["random_gap"]["mean"])
            keys[stem + "_ci"] = interval(row["random_gap"])
            if tag not in original:
                continue
            # All eight draws per decision in both UKP arms were parsed.
            ref = original[tag]
            assert ref["info"]["unparsed"] == 0
            n = row["adopted"]
            unflagged = n - row["flagged_count"]
            none = round(n * row["p0"]["mean"] / row["pv"]["mean"])
            assert n == ref["adopting_votes"] and n > none
            assert abs((unflagged - none) / n - row["gap"]["mean"]) < 1e-9
            keys[stem + "_none_n"] = count(none)
            keys[stem + "_votes_n"] = count(n)
            keys[stem + "_draws_n"] = count(8 * row["n"])
            keys[stem + "_detected"] = count(round(n * ref["union"]["mean"]))
            keys[stem + "_counted"] = count(row["flagged_count"])
            keys[stem + "_topics"] = count(row["contributing"])
            keys[stem + "_misses"] = of(unflagged - none, unflagged)
            keys[stem + "_tip"] = pct(row["threshold"]["mean"])
            keys[stem + "_tip_ci"] = interval(row["threshold"])
            keys[stem + "_bonf"] = pts(row["bonferroni_3"][0])
            keys[stem + "_omit"] = " to ".join(pts(v) for v in row["omit_topic_range"])
        keys["rob_omit_min"] = pts(min(v["omit_topic_range"][0] for v in runs.values()
                                       if "omit_topic_range" in v))
    path = SUM / "debate_checklist_excess.json"
    if path.exists():
        for tag, row in json.loads(path.read_text()).items():
            stem = "check_" + tag.removeprefix("main_")
            keys[stem + "_n"] = count(row["units"])
            keys[stem + "_endorsed"] = pct(row["field_peers"]["mean"])
            keys[stem + "_upper"] = pct(row["needed_max"]["mean"])
            keys[stem + "_excess"] = pts(row["excess"]["mean"])
            keys[stem + "_ci"] = interval(row["excess"])
    path = SUM / "debate_validate.json"
    if path.exists():
        row = json.loads(path.read_text())["planted"]["gemma:reason"]
        assert row["unparsed"] == 0 and row["items"] % 3 == 0
        n = 2 * row["items"] // 3
        spec = row["specificity"]
        keys["spec_n"] = of(round(spec["mean"] * n), n)
        keys["spec_pct"] = pct(spec["mean"], 2)
        keys["spec_lo"] = pct(spec["lo90"], 2)
    return keys


def main() -> None:
    runs = {"p": RUNS["p"]} if "--pilot" in sys.argv else {k: v for k, v in RUNS.items() if k != "p"}
    keys: dict[str, str] = planted_keys()
    keys.update(mixed_keys())
    keys.update(judge_keys())
    keys.update(reason_keys())
    keys.update(followup_keys())
    keys.update(trace_keys())
    keys.update(cause_keys())
    keys.update(validate_keys())
    keys.update(source_keys())
    keys.update(revision_keys())
    keys.update(extension_keys())
    keys.update(field_keys())
    keys.update(openrouter_keys())
    keys.update(robustness_keys())
    for prefix, tag in runs.items():
        keys.update(run_keys(prefix, tag))
    # Public release: use the screening counts in place of the private first replies.
    counts_path = WS / "results" / "screening.json"
    if counts_path.exists() and "--pilot" not in sys.argv:
        screens = json.loads(counts_path.read_text())
        for prefix in ("g", "d", "q"):
            for name, value in screens[RUNS[prefix]].items():
                keys.setdefault(f"{prefix}_{name}", count(value))
        keys.setdefault("t_union_questions", count(screens["union_questions"]))
    # ranges over the models that ran parts A and B (keys a3_*)
    honest, arms = [], []
    for tag in ("main", "main_ds", "main_qw"):
        f, g = SUM / f"debate_{tag}_honest.json", SUM / f"debate_{tag}_dissenter_arms.json"
        if f.exists():
            honest.append(json.loads(f.read_text())["contrasts"])
        if g.exists():
            arms.append(json.loads(g.read_text())["contrasts"])
    if honest:
        keys["a3_models"] = count(len(honest))
        vals = [c["noise_share"]["mean"] for c in honest]
        keys["a3_noise_min"], keys["a3_noise_max"] = pct(min(vals), 0), pct(max(vals), 0)
        for name in ("votes_lone", "votes_member", "peers_adopt", "content_member"):
            vals = [c[name]["mean"] for c in honest]
            keys[f"a3_{name}_min"], keys[f"a3_{name}_max"] = pts(min(vals)), pts(max(vals))
    if arms:
        for name in ("real_minus_restate", "restate_minus_dvote", "crossed_argued_minus_voted"):
            vals = [c[name]["mean"] for c in arms]
            keys[f"a3_{name}_min"], keys[f"a3_{name}_max"] = pts(min(vals)), pts(max(vals))
    # live calls of all registered parts (the probes of the labellers are not counted)
    calls = [ledger_calls(name) for name in ("debate", "trace", "cause", "validate", "source", "extend",
                                           "convarg", "field", "field_new")]
    if calls[0] is not None:
        keys["ledger_calls"] = count(round(sum(n or 0 for n in calls), -3))
    # the tests listed in the table of registered hypotheses of the paper
    listed = ([f"{p}_hyp_A{i}" for p in "gd" for i in range(1, 7)]
              + [f"{p}_b_hyp_B{i}" for p in "gd" for i in range(1, 4)]
              + [f"m_{mod}_hyp_D{i}" for mod in ("gemma", "deepseek") for i in (1, 2)]
              + [f"{p}_h_hyp_H{i}" for p in "gd" for i in range(1, 6)]
              + [f"{p}_hyp_A{i}" for p in "q" for i in range(1, 6)]  # A6 is no hypothesis of part I
              + [f"{p}_b_hyp_B{i}" for p in "q" for i in range(1, 4)]
              + [f"{p}_h_hyp_H{i}" for p in "q" for i in range(1, 6)]
              + [f"{p}_x_hyp_G{i}" for p in "dq" for i in range(1, 5)]
              + [f"{p}_hyp_E{i}" for p in ("jg", "jd") for i in (1, 2)])
    outcomes = [keys[k] for k in listed if keys.get(k) in ("held", "failed")]
    keys["t1_tests"] = count(len(outcomes))
    keys["t1_held"] = count(outcomes.count("held"))
    keys["t1_failed"] = count(outcomes.count("failed"))
    if "--pilot" in sys.argv:  # the paper's keys start with g, so the pilot stands in for it
        keys.update({"g" + k[1:]: v for k, v in keys.items()})
    # the abstract prints the same ranges without decimals
    for k in ("all_af_min", "all_af_max", "all_mention_max", "t_trace_refers_min",
              "t_trace_refers_max"):
        if k in keys:
            keys[k + "_r"] = f"{float(keys[k].rstrip('%').rstrip(chr(92))):.0f}\\%"
            keys[k + "_n"] = f"{float(keys[k].rstrip('%').rstrip(chr(92))):.0f}"  # for tables
    # a mark for every test outcome: a dagger after an estimate whose registered test failed
    for k in [k for k in keys if "_hyp_" in k and keys[k] in ("held", "failed", "not tested")]:
        keys[k + "_mark"] = "$^{\\dagger}$" if keys[k] == "failed" else ""
    lines = ["% Generated by make_numbers.py. Do not edit.", "\\makeatletter",
             "\\newcommand{\\N}[1]{\\ifcsname num@\\detokenize{#1}\\endcsname\\csname "
             "num@\\detokenize{#1}\\endcsname\\else\\textbf{??\\detokenize{#1}??}\\fi}"]
    for k in sorted(keys):
        lines.append(f"\\expandafter\\def\\csname num@\\detokenize{{{k}}}\\endcsname{{{keys[k]}}}")
    lines.append("\\makeatother")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(keys)} keys written to {OUT.name}")
    if "--check" in sys.argv:
        used = set()
        for tex in HERE.glob("*.tex"):
            if tex.name != OUT.name and not tex.name.startswith("._"):
                used |= set(re.findall(r"\\N\{([^}]+)\}", tex.read_text()))
        missing = sorted(used - set(keys))
        print(f"{len(used)} keys used in the paper's .tex files, {len(missing)} undefined")
        for k in missing:
            print("  missing", k)
        if missing:  # an undefined key prints ?? in the PDF, so the build must stop
            sys.exit(1)


if __name__ == "__main__":
    main()
