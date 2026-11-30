"""HTML building blocks for the Streamlit UI. All user text is escaped."""
from __future__ import annotations

from html import escape

from resumelens.matcher import MatchResult
from resumelens.skills import find_skill_spans

SIGNAL_COLORS = {"skill": "#2f6f5e", "semantic": "#4a6fa5", "text": "#c08a3e"}
SIGNAL_NAMES = {"skill": "Skills", "semantic": "Meaning", "text": "Wording"}
VERDICT_CLASS = {"Strong match": "v-strong", "Good match": "v-good",
                 "Partial match": "v-partial", "Weak match": "v-weak"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.rl-head h1 {font-size: 2rem; margin: 0; letter-spacing: -0.02em;}
.rl-head p {color: #5b6472; margin: .2rem 0 1rem;}
.card {border: 1px solid #e3e6ea; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
       background: #fff; display: grid; grid-template-columns: 44px 1fr 92px; gap: 14px; align-items: center;}
.card .rank {font-size: 1.4rem; font-weight: 700; color: #9aa3ad; text-align: center;}
.card .name {font-weight: 600; font-size: 1.02rem;}
.card .meta {font-size: .82rem; color: #5b6472; margin-top: 2px;}
.card .score {font-size: 1.6rem; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums;}
.bar {display: flex; height: 10px; border-radius: 5px; overflow: hidden; background: #eef0f3; margin: 8px 0 6px;}
.bar span {display: block; height: 100%;}
.bar .lost {background: repeating-linear-gradient(45deg,#eef0f3,#eef0f3 3px,#dfe3e8 3px,#dfe3e8 6px);}
.chip {display: inline-block; font-size: .74rem; padding: 1px 8px; border-radius: 999px; margin: 2px 4px 0 0;
       border: 1px solid #e3e6ea; background: #f7f8fa;}
.chip.miss {border-color: #f1c4c0; background: #fdf1f0; color: #9b2c22;}
.chip.hit {border-color: #bfdcd2; background: #eef7f3; color: #1f5546;}
.pill {font-size: .72rem; font-weight: 600; padding: 2px 8px; border-radius: 6px; margin-left: 8px;}
.v-strong {background:#e3f2ec; color:#1f5546;} .v-good {background:#e7eef8; color:#2c4d7d;}
.v-partial {background:#fbf1e1; color:#7a5212;} .v-weak {background:#f1f2f4; color:#5b6472;}
.legend span {display:inline-flex; align-items:center; margin-right:14px; font-size:.8rem; color:#5b6472;}
.legend i {width:10px; height:10px; border-radius:2px; display:inline-block; margin-right:5px;}
.resume {font-size: .88rem; line-height: 1.55; border: 1px solid #e3e6ea;
         border-radius: 10px; padding: 14px 16px; background: #fcfcfd; max-height: 560px; overflow-y: auto;}
mark {padding: 0 2px; border-radius: 3px;}
mark.req {background: #cfeadf;} mark.pref {background: #dce6f5;} mark.other {background: #eceef1;}
mark.listed {text-decoration: underline dotted;}
.align {display:grid; grid-template-columns: 1fr 1fr 64px; gap: 10px; padding: 8px 0;
        border-bottom: 1px solid #eef0f3; font-size: .85rem; align-items: center;}
.align > div {min-width: 0; overflow-wrap: anywhere;}
.align .req {font-weight: 600;} .align .line {color: #3d4450;}
.sim {font-variant-numeric: tabular-nums; font-weight: 600; text-align: right;}
.sim.hi {color:#1f5546;} .sim.mid {color:#7a5212;} .sim.lo {color:#9b2c22;}
</style>
"""


def legend() -> str:
    items = "".join(f'<span><i style="background:{SIGNAL_COLORS[k]}"></i>{SIGNAL_NAMES[k]}</span>'
                    for k in ("skill", "semantic", "text"))
    return (f'<div class="legend">{items}<span><i class="lost" style="background:#dfe3e8"></i>'
            "Lost to experience gate</span></div>")


def score_bar(r: MatchResult) -> str:
    """Bar = score split by signal; hatched tail = what the experience gate removed."""
    segs = "".join(
        f'<span title="{SIGNAL_NAMES[k]}: {v * r.multiplier:.2f}" '
        f'style="width:{v * r.multiplier * 100:.1f}%;background:{SIGNAL_COLORS[k]}"></span>'
        for k, v in r.contributions.items())
    lost = sum(r.contributions.values()) * (1 - r.multiplier)
    return f'<div class="bar">{segs}<span class="lost" style="width:{lost * 100:.1f}%"></span></div>'


def years_label(y: float) -> str:
    return f"{y:.1f}".rstrip("0").rstrip(".") + (" yr" if y == 1 else " yrs")


def candidate_card(rank_no: int, r: MatchResult) -> str:
    miss = "".join(f'<span class="chip miss">{escape(s)}</span>' for s in r.missing_required[:6])
    exp = years_label(r.years_found) if r.years_found is not None else "years not stated"
    asked = f" / {years_label(r.years_asked)} asked" if r.years_asked is not None else ""
    return f"""
<div class="card">
  <div class="rank">{rank_no}</div>
  <div>
    <div class="name">{escape(r.name)}<span class="pill {VERDICT_CLASS[r.verdict]}">{r.verdict}</span></div>
    {score_bar(r)}
    <div class="meta">{len(r.matched_required)} required skills matched · {exp}{asked}
      {'· missing: ' + miss if miss else ''}</div>
  </div>
  <div class="score">{r.score:.2f}</div>
</div>"""


def highlighted_resume(text: str, r: MatchResult) -> str:
    """Resume text with skill mentions marked by role (required / preferred / other)."""
    req, pref = set(r.matched_required), set(r.matched_preferred)
    out, pos = [], 0
    for start, end, skill in find_skill_spans(text):
        cls = "req" if skill in req else "pref" if skill in pref else "other"
        if r.skill_evidence.get(skill, 1.0) < 1.0:
            cls += " listed"
        out.append(escape(text[pos:start]))
        out.append(f'<mark class="{cls}" title="{escape(skill)}">{escape(text[start:end])}</mark>')
        pos = end
    out.append(escape(text[pos:]))
    # <br> instead of raw newlines: blank lines would end the HTML block and let
    # Markdown re-parse "- " bullets, mangling the resume layout.
    body = "".join(out).strip().replace("\r", "").replace("\n", "<br>")
    return f'<div class="resume">{body}</div>'


def alignment_rows(r: MatchResult) -> str:
    if not r.alignments:
        return "<p>Semantic model not available.</p>"
    rows = []
    for a in r.alignments:
        cls = "hi" if a.similarity >= 0.5 else "mid" if a.similarity >= 0.35 else "lo"
        rows.append(f'<div class="align"><div class="req">{escape(a.requirement)}</div>'
                    f'<div class="line">{escape(a.best_line)}</div>'
                    f'<div class="sim {cls}">{a.similarity:.2f}</div></div>')
    head = ('<div class="align" style="font-size:.75rem;color:#5b6472;text-transform:uppercase">'
            "<div>Job requirement</div><div>Best supporting resume line</div><div>Sim.</div></div>")
    return head + "".join(rows)
