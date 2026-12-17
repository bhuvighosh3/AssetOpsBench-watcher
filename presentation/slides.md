---
theme: default
colorSchema: light
title: 'Fast Alarm Triage with Typed Decision Models'
fonts:
  sans: 'Helvetica Neue'
  serif: 'Charter'
  mono: 'Menlo'
  provider: none
highlighter: shiki
drawings:
  persist: false
transition: fade
mdc: true
---

<div style="position:absolute;inset:0;padding:2.4rem 3rem 2rem 3rem;display:flex;flex-direction:column;background:#fff">

<div style="position:absolute;left:0;top:0;bottom:0;width:10px;background:#0f2b46"></div>

<div class="kicker">COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026</div>

<div style="margin-top:auto">
<div class="kicker"><b>The Watcher</b>Fast alarm triage with typed decision models</div>
<div style="font-family:var(--serif);font-size:3.1rem;font-weight:700;color:#0f2b46;line-height:1.04;letter-spacing:-0.015em;margin-top:0.6rem">Most industrial alarms<br/>don't need an LLM</div>
<div style="margin-top:1rem;width:72px;height:3px;background:#1f5f9e"></div>
</div>

<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:28px;margin-top:2rem;max-width:46rem">
<div class="stat"><div class="n" style="font-size:1.45rem">0.794</div><div class="l">best weighted score (council)</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">+0.10</div><div class="l">over rules, p = 0.002</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">~0.5 s</div><div class="l">per alarm, vs 5–30 s for an LLM</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">51%</div><div class="l">of alarms never reach the LLM</div></div>
</div>

<div style="margin-top:auto;display:flex;gap:2.2rem;font-size:0.66rem;color:#5b6875;border-top:1px solid #e1e6eb;padding-top:0.6rem">
<span style="color:#0f2b46;font-weight:700">Team 4</span>
<span>Nitish Ramaraj · nr3061</span>
<span>Gultaj Seyid · gs3511</span>
<span>Amy Nyemah · ahn2126</span>
<span>Bhuvi Ghosh · bpg2131</span>
</div>

</div>

<!--
[0:10 · Bhuvi] One sentence: "We built a fast triage layer that answers most industrial alarms itself and only calls the expensive LLM when it is unsure." Then go.
-->

---

<div class="arc"><span class="on">Problem</span><span class="">Approach</span><span class="">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>01</b>The problem</div>

# Every alarm gets the most expensive answer

<div class="lead">A plant raises hundreds of alarms a day. Today each one is sent to an <b>LLM Investigator</b> agent that reads sensors, work orders and history, then writes a diagnosis.</div>

<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:28px;margin-top:40px">
<div class="stat"><div class="n">200</div><div class="l">alarms per day<br/>at one site</div></div>
<div class="stat"><div class="n">5–30 s</div><div class="l">per alarm for the<br/>LLM Investigator</div></div>
<div class="stat"><div class="n">$0.10–0.50</div><div class="l">per alarm in<br/>LLM calls</div></div>
<div class="stat dark"><div class="n">$20–100</div><div class="l">per day, 1–2 hours of<br/>wall-clock, every day</div></div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:44px">
<div class="panel accent"><h4>But most alarms are routine</h4><div class="body">A filter that needs changing or a sensor blip does not need a paragraph of LLM reasoning. Operators need six quick answers: <b>what to do, what broke, how urgent, and is it already being handled</b>.</div></div>
<div class="panel quiet"><h4>Our question</h4><div class="body">Can a <b>sub-second typed decision model</b> answer those six questions well enough that only the <b>uncertain</b> alarms go to the LLM?</div></div>
</div>

<div class="small" style="margin-top:36px">Investigator cost and latency are planning estimates for a full LLM agent; we did not run the Investigator itself on the benchmark.</div>

<!--
[0:45 · Bhuvi] Land the pain: every alarm, slow and paid. Then the turn: most alarms are routine. End on the question.
-->

---

<div class="arc"><span class="done">Problem</span><span class="on">Approach</span><span class="">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>02</b>Our approach</div>

# The Watcher: answer fast, escalate only when unsure

<div class="flow" style="margin-top:34px">
<div class="box soft"><div class="box-title">Alarm</div><div class="body">sensor snapshot, equipment, severity, open work orders, related alarms</div></div>
<div class="arrow">→</div>
<div class="box dark" style="flex:1.5"><div class="box-title">Watcher: typed decision model</div><div class="body">No text generation. Each question is a <b>probability distribution over fixed answers</b>. Under a second, $0 locally.</div></div>
<div class="arrow">→</div>
<div class="box" style="flex:1.3">
<div class="body"><span class="ok">Confident</span> (margin ≥ 0.5)<br/>→ resolve directly</div>
<div style="height:8px"></div>
<div class="body"><span class="mid">Unsure</span> (margin &lt; 0.5)<br/>→ escalate to the LLM Investigator</div>
</div>
</div>

<div class="label" style="margin-top:52px">The six questions, and how much each counts</div>

<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:18px;margin-top:14px">
<div class="stat"><div class="n" style="font-size:1.5rem">25%</div><div class="l"><b>Action</b><br/>ignore · keep watching · wake investigator · alert human</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">20%</div><div class="l"><b>Failure mode</b><br/>what is failing</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Failure code</b><br/>FC001–FC010</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Urgency</b><br/>1 routine – 5 critical</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Covered by a WO?</b><br/>already being handled</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">10%</div><div class="l"><b>Same root cause?</b><br/>as another alarm</div></div>
</div>

<div class="small" style="margin-top:40px">Margin = P(top answer) − P(second answer) on the action question. Because every model outputs probabilities, we can also <b>average models after the fact</b> (a "council") at zero extra inference cost.</div>

<!--
[0:40 · Bhuvi] Typed = fixed answers with probabilities, not free text. That gives us two things for free: a confidence to gate on, and models we can average.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="on">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>03</b>Why it's hard</div>

# A benchmark built to break simple rules

<div style="display:grid;grid-template-columns:1.05fr 1fr;gap:26px 28px;margin-top:12px">

<div>
<div class="lead"><b>45 hand-labelled alarms</b> on 6 equipment types (chillers, pumps, hydraulics, AHUs, motors, compressors): <b>270 decisions</b>. A separate 8-alarm pool is the only source of few-shot examples.</div>

<div class="panel dark" style="margin-top:14px">
<h4>Four rule-breaking categories</h4>
<div class="body" style="display:grid;grid-template-columns:auto 1fr;gap:3px 10px">
<b style="color:#9cc3e8">A</b><span>Severity says one thing, the right action another</span>
<b style="color:#9cc3e8">B</b><span>Several plausible failure modes</span>
<b style="color:#9cc3e8">C</b><span>A work order exists but doesn't cover this fault</span>
<b style="color:#9cc3e8">D</b><span>Root cause shared across different equipment</span>
</div>
</div>
</div>

<div>
<div class="label">What today's rule baseline gets right, per question</div>
<div class="bars" style="grid-template-columns:8.5rem 1fr 2.8rem;margin-top:10px">
<span>Root cause</span><div class="track"><div class="fill rules" style="width:93%"></div></div><span>0.93</span>
<span>Covered by WO</span><div class="track"><div class="fill rules" style="width:89%"></div></div><span>0.89</span>
<span>Urgency</span><div class="track"><div class="fill rules" style="width:86%"></div></div><span>0.86</span>
<span><b>Action</b></span><div class="track"><div class="fill rules" style="width:73%"></div></div><span><b>0.73</b></span>
<span>Failure code</span><div class="track"><div class="fill rules" style="width:60%"></div></div><span>0.60</span>
<span><b>Failure mode</b></span><div class="track"><div class="fill alert" style="width:31%"></div></div><span><b>0.31</b></span>
</div>
<div class="panel accent" style="margin-top:14px"><div class="body">Rules (severity + state) score <b>0.691</b> in under 1 ms and get the action right <b>33/45</b> times, but they can't say <b>what is failing</b>. A model has to beat that, in under a second.</div></div>
</div>

</div>

<div class="small" style="margin-top:12px">Extends IBM's AssetOpsBench with the 45-alarm suite, a pluggable <code>DecisionBackend</code> interface and a shared scorer (<code>alarm_loader.py</code>, <code>triage_common.py</code>).</div>

<!--
[0:45 · Bhuvi] Rules are a strong, honest baseline: great on action, blind on diagnosis. That's the gap we're closing.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="on">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>04</b>Design space</div>

# Why we tried so many kinds of model

<div class="lead">A plant's constraints decide which model can ship: OT data often <b>can't leave the site</b>, every alarm must be <b>cheap</b> and <b>fast</b>, and operators want models they can <b>audit</b>.</div>

<div class="tbl-md" style="margin-top:22px">

| Family | What we ran | Why try it | On&#8209;prem | Open | No training | Latency | Score |
|---|---|---|:-:|:-:|:-:|---|---|
| Rules | severity + state | What plants use today; the anchor | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | <1 ms | 0.691 |
| Classical ML | logistic regression, boosting | Is any ML needed at all? | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="bad">✗</span> | 2 ms | 0.670 |
| Fine-tuned encoders | Laya, ModernBERT | Small and local, trained on 30k synthetic alarms | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="bad">✗</span> | ~0.1 s | 0.421 / 0.684 |
| Open LLMs, log-prob | Qwen 0.5–3B, reranker, NLI | Off-the-shelf, no training, runs on a laptop | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | 0.6 s (L4) | 0.599 |
| Typed open models | **Strands 2B** · Kev 0.8B · jevos | Built for typed decisions, rules in the prompt | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | **0.46 s** · 4 s · 21 s | **0.720** · 0.58 · 0.65 |
| Hosted typed API | **Jev** | Quality ceiling, but data leaves the site | <span class="bad">✗</span> | <span class="bad">✗</span> | <span class="ok">✓</span> | 0.1 s, ~$0.002 | **0.766** |

</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:34px">
<div class="panel accent"><div class="body"><b>Best fully on-prem:</b> Strands 2B, 0.720 at $0 on one L4 GPU.</div></div>
<div class="panel"><div class="body"><b>Best overall:</b> average Strands with the Jev API, 0.794. The trade is quality vs keeping data local.</div></div>
</div>

<!--
[0:50 · Gultaj] Each row answers a deployment question. Don't read the table: point at the on-prem column, then at the two winners.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="on">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>05</b>Bottleneck → optimization</div>

# Making open LLMs fast enough to triage

<div style="display:grid;grid-template-columns:1.1fr 1fr;gap:26px 28px;margin-top:12px">

<div>
<div class="panel dark"><h4>Bottleneck: 24 forward passes per alarm</h4><div class="body">An open LLM scores 6 questions × 4 option orders = <b>24 prompts</b>. Each one re-encodes the same ~1,700-token alarm context.</div></div>

<div class="flow" style="margin-top:14px">
<div class="box"><div class="label">Before: naive</div><div style="font-family:var(--serif);font-size:1.75rem;font-weight:700;color:#0f2b46">11.5 s</div><div class="small">per alarm, 24 full passes</div></div>
<div class="arrow">→</div>
<div class="box" style="border-color:#1f5f9e;border-width:1.5px"><div class="label" style="color:#1f5f9e">After: KV-cache reuse</div><div style="font-family:var(--serif);font-size:1.75rem;font-weight:700;color:#1f5f9e">1.8 s</div><div class="small">encode alarm once, batch 24 short suffixes</div></div>
</div>

<div style="margin-top:14px;display:flex;gap:10px;align-items:center">
<div class="stat dark" style="flex:0 0 7rem"><div class="n">6.3×</div><div class="l">faster</div></div>
<div class="body">Identical decisions before and after. Batch size adapts to a KV-memory budget, so it runs on a 16 GB Mac (Qwen 0.5B, Apple MPS).</div>
</div>
</div>

<div>
<div class="panel"><h4>Second bottleneck: position bias</h4><div class="body">Small LLMs favour whichever option comes first. Fix: show the options in <b>4 cyclic orders</b> and average in label space. That is why there are 4 orders above.</div></div>

<div class="label" style="margin-top:16px">Score with vs without debiasing, 45 alarms</div>
<div class="tbl-md" style="margin-top:6px">

| Model | No debias | 4 orders | Effect |
|---|---|---|---|
| Qwen 0.5B (4 prompts) | 0.26–0.27 | 0.36–0.46 | <span class="ok">+0.09 to +0.19</span> |
| Qwen 1.5B (4 prompts) | 0.53–0.59 | 0.44–0.56 | <span class="bad">no gain</span> |

</div>
<div class="small" style="margin-top:6px">Debiasing is essential for the smallest model and unnecessary at 1.5B. 1.5B baselines ran on an L4, ablations on Apple MPS (a same-model cross-device check matched 266/270 decisions).</div>
</div>

</div>

<!--
[0:50 · Nitish] The systems win is the KV cache: same answers, 6.3x faster. Debiasing: big for 0.5B, not needed at 1.5B. That's a new result on the 45 alarms.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="on">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>06</b>Hypothesis → measurement</div>

# What we predicted, and what we measured

<div class="tbl-md" style="margin-top:10px">

| Hypothesis | Change we made | Predicted | Measured on 45 alarms | |
|---|---|---|---|:-:|
| Typed outputs avoid slow text generation | Pointer-head models (Strands 2B) | Sub-second, $0 | 0.46 s/alarm, $0 | <span class="ok">✓</span> |
| Shared prefix removes repeated encoding | KV cache across 24 prompts | ~6× faster | **6.3×**, identical decisions | <span class="ok">✓</span> |
| Rules in the prompt beat synthetic fine-tuning | Equipment profiles + decision rules | Better on real alarms | Strands **0.720** vs Laya **0.421** | <span class="ok">✓</span> |
| One head per question fixes Laya's confusion | Plain ModernBERT, 6 fixed-label heads | Better than Laya | **0.684** vs 0.421, CI &#91;+0.21, +0.32&#93; | <span class="ok">✓</span> |
| Averaging models cancels their errors | Post-hoc council, Strands + Jev | +5–10% over best single | +0.10 over rules (p = 0.002); +0.03 over Jev (p = 0.16) | <span class="mid">~</span> |
| Permutations remove position bias | 4 cyclic option orders | +10–15% | +0.09 to +0.19 at 0.5B; none at 1.5B | <span class="mid">~</span> |
| Synthetic data teaches real patterns | Fine-tune on 30k synthetic alarms (Laya) | High real accuracy | 83% synthetic → **33%** real | <span class="bad">✗</span> |
| A small model can route to a bigger one | 1.5B → 3B cascade on confidence | 3B quality, lower cost | 0.563, below 3B alone (0.599) | <span class="bad">✗</span> |
| Few-shot examples help | 8 examples in the prompt | Higher score | 8-alarm gain was leakage; none on 45 | <span class="bad">✗</span> |

</div>

<div class="panel accent" style="margin-top:12px"><div class="body"><b>Four held, two partly, three failed.</b> The failures taught us the most: models whose confidence doesn't track correctness can't route, and synthetic data from 8 alarms can't teach real diversity.</div></div>

<!--
[1:00 · Nitish] This is the HPML core. Walk the colours: green, amber, red. Spend the time on the red rows.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="on">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>07</b>Results</div>

# 45 held-out alarms: who wins

<div class="bars" style="margin-top:14px">
<span class="hdr">Backend</span><span class="hdr">Weighted score (0–1)</span><span class="hdr">Score</span><span class="hdr">Actions</span><span class="hdr">Latency</span>
<b>Council: Strands + Jev</b><div class="track"><div class="fill ens" style="width:79.4%"></div></div><b>0.794</b><b>35/45</b><span>~0.5 s</span>
<span>Jev (hosted API)</span><div class="track"><div class="fill hosted" style="width:76.6%"></div></div><span>0.766</span><span>29/45</span><span>0.1 s</span>
<b>Strands 2B (on-prem)</b><div class="track"><div class="fill local" style="width:72.0%"></div></div><b>0.720</b><span>31/45</span><span>0.46 s</span>
<span>Rules v2 (baseline)</span><div class="track"><div class="fill rules" style="width:69.1%"></div></div><span>0.691</span><span>33/45</span><span>&lt;1 ms</span>
<span>ModernBERT, 6 heads</span><div class="track"><div class="fill weak" style="width:68.4%"></div></div><span>0.684</span><span>31/45</span><span>~0.1 s</span>
<span>Logistic regression</span><div class="track"><div class="fill weak" style="width:67.0%"></div></div><span>0.670</span><span>33/45</span><span>2 ms</span>
<span>jevos (CPU, int8)</span><div class="track"><div class="fill weak" style="width:65.4%"></div></div><span>0.654</span><span>20/45</span><span>21 s</span>
<span>Qwen council 0.5B+3B+reranker</span><div class="track"><div class="fill weak" style="width:62.4%"></div></div><span>0.624</span><span>24/45</span><span>~3.6 s</span>
<span>Qwen 2.5 3B</span><div class="track"><div class="fill weak" style="width:59.9%"></div></div><span>0.599</span><span>25/45</span><span>0.6 s</span>
<span>Kev 0.8B</span><div class="track"><div class="fill weak" style="width:58.3%"></div></div><span>0.583</span><span>17/45</span><span>4 s</span>
<span>Laya (fine-tuned)</span><div class="track"><div class="fill weak" style="width:42.1%"></div></div><span>0.421</span><span>15/45</span><span>0.3 s</span>
</div>

<div class="legend" style="margin-top:10px">
<span><i style="background:#0f2b46"></i>ensemble</span>
<span><i style="background:#b7791f"></i>hosted API</span>
<span><i style="background:#1f5f9e"></i>on-prem</span>
<span><i style="background:#c4d3e3"></i>on-prem, below rules</span>
<span><i style="background:#9aa6b2"></i>rules</span>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:12px">
<div class="panel accent"><div class="body"><b>Models win on diagnosis.</b> Jev's failure code 0.87 vs rules 0.60; failure mode 0.56 vs 0.31.</div></div>
<div class="panel"><div class="body"><b>Rules still win on action.</b> A 2 ms logistic regression ties them at 33/45.</div></div>
<div class="panel"><div class="body"><b>Strands + Jev + Kev</b> gets the most actions right: 38/45 (score 0.792).</div></div>
</div>

<!--
[0:55 · Gultaj] Top three: council, Jev, Strands. Point out the dashed story: rules are hard to beat on action; models earn their keep on diagnosis. 25+ runs in total: full table in backup.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="on">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>08</b>Validation</div>

# How we know the gains are real

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:26px">
<div class="stat dark"><div class="n">+0.10</div><div class="l">council vs rules<br/>95% CI [+0.04, +0.16], p = 0.002</div></div>
<div class="stat"><div class="n">+0.03</div><div class="l">council vs Jev (best single)<br/>CI [−0.01, +0.07], p = 0.16: not yet</div></div>
<div class="stat"><div class="n">266/270</div><div class="l">identical decisions, same Qwen model<br/>on Apple MPS vs NVIDIA L4</div></div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:40px">
<div class="panel"><h4>Methods</h4><div class="body">
• <b>Held-out test set:</b> few-shot examples only from a separate 8-alarm pool<br/>
• <b>Exact paired sign-flip tests</b> + paired bootstrap CIs, Holm-corrected per family<br/>
• <b>Councils declared before scoring</b>; leave-one-alarm-out selection gives 0.784, so the pick isn't luck<br/>
• Rule baselines as <b>deterministic anchors</b>: same score every run
</div></div>
<div class="panel accent"><h4>What the tests say</h4><div class="body">
• Council beats rules and Strands, significantly<br/>
• ModernBERT beats Laya: +0.263, CI [+0.21, +0.32]<br/>
• Jev beats every Qwen configuration by 0.14–0.41<br/>
• <b>45 alarms can't separate the top three yet.</b> That's the next thing to fix: more labelled alarms
</div></div>
</div>

<div class="small" style="margin-top:30px">Every number here is regenerated from <code>results/</code> by <code>significance_45.py</code> and <code>team_council.py --all</code>; tests pin the published values.</div>

<!--
[0:40 · Nitish] Be the honest one: significant against rules, not yet against Jev. That honesty is a strength with this audience.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="on">Demo</span><span class="">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>09</b>Demo · a real alarm from the test set</div>

# One alarm, four answers

<div style="display:grid;grid-template-columns:0.95fr 1.25fr;gap:26px 28px;margin-top:10px">

<div>
<div class="panel quiet" style="font-family:var(--mono);font-size:0.62rem;line-height:1.6">
<b>ALR-CH6-A03</b> · Chiller 6 · category A<br/>
"Oil pressure trending low<br/>(18 psi, informational alert)"<br/>
Severity <b>1 of 5</b> · state: active<br/>
Condenser water 91.3 °F · flow 46.5 GPM<br/>
Efficiency 0.71 · load 78%<br/>
No open work orders · 1 alarm in 7 days
</div>
<div class="panel accent" style="margin-top:12px"><div class="body"><b>Correct answer:</b> wake the investigator. A severity-1 "informational" alert that is really a failing compressor motor (FC002).</div></div>
</div>

<div class="tbl-md">

| Who | Action | Confidence | Result |
|---|---|---|---|
| Rules v2 | keep_watching | — | <span class="bad">✗ trusts the severity</span> |
| Qwen 2.5 3B | keep_watching | **1.00** | <span class="bad">✗ confidently wrong</span> |
| Strands 2B · 0.45 s | wake_investigator | 0.41 | <span class="ok">✓</span> |
| Jev API · 0.10 s | wake_investigator | 0.43 | <span class="ok">✓</span> |
| **Council** | **wake_investigator** | 0.42, margin 0.13 | <span class="ok">✓ and escalates</span> |

</div>

</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:30px">
<div class="panel"><div class="body"><b>The Watcher catches what rules miss</b> and wakes the investigator in under a second. Its diagnosis is still off (it guesses condenser fouling, FC004), which is exactly why a low margin hands it to the LLM.</div></div>
<div class="panel warn"><div class="body"><b>Why Qwen can't gate:</b> across 45 alarms, 3B's action confidence ranks wrong answers <i>above</i> right ones (AUROC 0.25). Here it is 100% sure and wrong.</div></div>
</div>

<!--
[1:00 · Amy] Read the alarm: severity 1, "informational". Rules ignore it, Qwen is 100% sure it's fine, both typed models wake the investigator. Low margin → escalated, which is right because the diagnosis needs the LLM.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="done">Demo</span><span class="on">Impact</span><span class="">Lessons</span></div>

<div class="kicker"><b>10</b>Impact</div>

# Half the alarms never reach the LLM

<div style="display:grid;grid-template-columns:1fr 1.15fr;gap:26px 28px;margin-top:12px">

<div>
<div class="label">Gate on Jev's confidence margin, 45 alarms</div>
<div class="tbl-lg" style="margin-top:6px">

| Margin ≥ | Resolved by Watcher | Error on resolved |
|---|---|---|
| 0 (no gate) | 100% | 35.6% |
| 0.10 | 86.7% | 30.8% |
| 0.20 | 75.6% | 23.5% |
| **0.50** | **51.1%** | **17.4%** |

</div>
<div class="small" style="margin-top:10px">Raising the bar trades coverage for accuracy: the alarms the Watcher keeps get easier, the hard ones go up.</div>
</div>

<div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px">
<div class="stat"><div class="n">~100</div><div class="l">of 200 alarms/day resolved<br/>in &lt;1 s, about $0</div></div>
<div class="stat"><div class="n">~100</div><div class="l">escalated to the<br/>LLM Investigator</div></div>
<div class="stat"><div class="n">$10–50</div><div class="l">per day, down from<br/>$20–100</div></div>
<div class="stat dark"><div class="n">~50%</div><div class="l">fewer LLM calls,<br/>fastest answers on routine alarms</div></div>
</div>
<div class="panel warn" style="margin-top:14px"><div class="body"><b>Not production-ready yet:</b> 17% error on resolved alarms is too high for safety-critical actions. Next: calibrate the gate and measure the Investigator's own error.</div></div>
</div>

</div>

<!--
[0:40 · Amy] These are the measured numbers, from Jev's probabilities. Be explicit about the 17% error: it's the open problem.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="done">Demo</span><span class="done">Impact</span><span class="on">Lessons</span></div>

<div class="kicker"><b>11</b>Lessons</div>

# What worked, and what didn't

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:14px">
<div class="panel pos"><h4><span class="ok">✓</span> Knowledge in the prompt</h4><div class="body">Decision rules + equipment profiles: Strands 0.720 zero-shot vs Laya 0.421 after 30k synthetic examples.</div></div>
<div class="panel pos"><h4><span class="ok">✓</span> Fixed-label heads</h4><div class="body">Plain ModernBERT with one head per question: 0.684, tied with Strands, 0.26 above Laya on the same encoder.</div></div>
<div class="panel pos"><h4><span class="ok">✓</span> Free ensembles</h4><div class="body">Averaging saved probabilities: 0.794, +0.10 over rules, no extra inference. Adding Kev: 38/45 actions.</div></div>
<div class="panel neg"><h4><span class="bad">✗</span> Synthetic fine-tuning</h4><div class="body">Laya: 83% on synthetic, 33% on real actions. 8 seed alarms can't teach real diversity.</div></div>
<div class="panel neg"><h4><span class="bad">✗</span> Few-shot examples</h4><div class="body">The 8-alarm gain was leakage: Strands 0.858 → 0.720 on held-out alarms. Few-shot hurt Qwen 1.5B, helped nothing.</div></div>
<div class="panel neg"><h4><span class="bad">✗</span> Confidence cascades</h4><div class="body">1.5B → 3B: 0.792 on 8 alarms, 0.563 on 45. Routing needs confidence that tracks correctness.</div></div>
</div>

<div class="panel dark" style="margin-top:34px"><div class="body" style="font-size:0.88rem"><b>Takeaway:</b> for industrial triage, <b>domain knowledge in a small typed model</b> beats more data, bigger generic LLMs, and clever routing, and a free council on top gives the best score we measured.</div></div>

<!--
[0:50 · Gultaj] Three greens, three reds, one sentence takeaway. Don't read the cards.
-->

---

<div class="kicker"><b>12</b>What's next · who did what</div>

# Next steps

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:12px">
<div class="panel accent"><h4>1 · Measure the Investigator</h4><div class="body">Run the LLM agent on the same 45 alarms so the cost saving and the error trade-off are measured, not estimated.</div></div>
<div class="panel accent"><h4>2 · More labelled alarms</h4><div class="body">45 alarms can't separate the top three. More sites and plant types, and operator feedback as labels.</div></div>
<div class="panel accent"><h4>3 · Calibrated gate</h4><div class="body">Calibrate before gating so the escalation threshold carries a guaranteed error rate.</div></div>
</div>

<div class="tbl-md" style="margin-top:16px">

| Member | Built | Key files |
|---|---|---|
| **Bhuvi Ghosh** (lead) | Watcher architecture, 45-alarm benchmark, eval framework, Strands, Laya | `alarm_loader.py`, `triage_common.py`, `strands_eval.py`, `src/laya/` |
| **Nitish Ramaraj** | Open-LLM backend (Qwen, reranker, NLI), KV cache 6.3×, debiasing, councils, cascades, significance testing | `qwen_backend.py`, `qwen_eval.py`, `team_council.py`, `significance_45.py` |
| **Gultaj Seyid** | Plain ModernBERT, classical baselines, jevos, unified decision eval, MCP end-to-end tests | `bert_baseline/`, `classical_baseline/`, `decision_eval.py` |
| **Amy Nyemah** | Kev 0.8B, Jev API client, Kev/Jev 45-alarm eval, selective automation | `kev_backend.py`, `jev_eval.py`, `jev_selective_eval.py` |

</div>

<div class="small" style="margin-top:10px">AI tools: Claude and GitHub Copilot for code and drafting; every experiment re-run and checked against ground truth (README §9).</div>

<!--
[0:30 · Amy or Bhuvi] Three next steps, then hand to questions.
-->

---

<div style="position:absolute;inset:0;padding:2.4rem 3rem 2rem 3rem;display:flex;flex-direction:column;background:#fff">

<div style="position:absolute;left:0;top:0;bottom:0;width:10px;background:#0f2b46"></div>

<div style="margin-top:auto">
<div style="font-family:var(--serif);font-size:3.1rem;font-weight:700;color:#0f2b46;line-height:1.05">Questions</div>
<div style="margin-top:1rem;width:72px;height:3px;background:#1f5f9e"></div>
<div class="lead" style="margin-top:1.1rem;color:#5b6875">A sub-second typed model answers the routine alarms; the LLM only sees the ones it is unsure about.</div>
</div>

<div style="margin-top:auto;display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;border-top:1px solid #e1e6eb;padding-top:0.7rem;font-size:0.62rem;color:#5b6875">
<div><div class="label">Code</div><div style="margin-top:3px;color:#16202b">github.com/bhuvighosh3/AssetOpsBench-watcher</div></div>
<div><div class="label">Dashboard</div><div style="margin-top:3px;color:#16202b">bhuvighosh3.github.io/AssetOpsBench-watcher/results/dashboard/</div></div>
<div><div class="label">Backup</div><div style="margin-top:3px;color:#16202b">Workflow, full leaderboard, Qwen deep dive, setup</div></div>
</div>

</div>

---

<div class="backup-tag">Backup</div>

# How we worked through the problem

## The course workflow, mapped to this talk

<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:8px;margin-top:18px">
<div class="stat dark"><div class="n" style="font-size:1.1rem">01</div><div class="l">Baseline<br/>rules, slide 4</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">02</div><div class="l">Measure<br/>slides 4–5</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">03</div><div class="l">Bottleneck<br/>slide 6</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">04</div><div class="l">Hypothesis<br/>slide 7</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">05</div><div class="l">Optimize<br/>slides 6–7</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">06</div><div class="l">Re-measure<br/>slide 8</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">07</div><div class="l">Validate<br/>slide 9</div></div>
<div class="stat dark"><div class="n" style="font-size:1.1rem">08</div><div class="l">Explain<br/>slides 10–12</div></div>
</div>

<div class="tbl-md" style="margin-top:22px">

| Component | Details |
|---|---|
| **Dataset** | 45 hand-labelled alarms, 6 equipment types, 4 rule-breaking categories, 270 decisions; separate 8-alarm few-shot pool |
| **Models** | Strands 2B, Jev (hosted API), Kev 0.8B, jevos (OpenVINO int8), Laya (ModernBERT 421M), plain ModernBERT (395M), Qwen 2.5 0.5B/1.5B/3B, Qwen3-Reranker 0.6B, ModernBERT-large NLI, logistic regression, gradient boosting |
| **Framework** | PyTorch 2.x, Hugging Face Transformers, Strands SDK, OpenVINO, MLX, scikit-learn |
| **Hardware** | NVIDIA L4 24 GB (GCE asia-northeast3); Apple M-series (Kev via MLX, Qwen 0.5B/reranker via MPS); Colab T4 / CPU |
| **Baseline** | Rules: severity + equipment state → deterministic action |

</div>

```bash
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git && cd AssetOpsBench-watcher && uv sync --group laya
PYTHONPATH=src python src/evaluation/rule_baseline.py --all      # 0.691
PYTHONPATH=src python src/evaluation/team_council.py --all       # councils vs Jev, exact tests
PYTHONPATH=src python src/evaluation/significance_45.py          # CIs + paired tests for every backend
```

---

<div class="backup-tag">Backup</div>

# Full leaderboard: every run on the 45 alarms

<div class="tbl-sm" style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:10px">

<div>

| Backend | Score | Actions |
|---|---|---|
| Council: Strands + Jev | **0.794** | 35/45 |
| Council: Strands + Jev + Kev | 0.792 | **38/45** |
| Jev zero-shot | 0.766 | 29/45 |
| Strands zero-shot | 0.720 | 31/45 |
| Strands few-shot | 0.720 | 31/45 |
| Rules v2 (severity + state) | 0.691 | 33/45 |
| ModernBERT, 6 heads | 0.684 | 31/45 |
| Logistic regression | 0.670 | 33/45 |
| Strands contrastive | 0.665 | 33/45 |
| Gradient boosting | 0.660 | 33/45 |
| jevos zero-shot | 0.654 | 20/45 |
| Rules v1 (severity only) | 0.647 | 25/45 |
| Rules v3 (full) | 0.631 | 33/45 |
| Qwen council 0.5B + 3B + reranker | 0.624 | 24/45 |
| Qwen 3B zero-shot | 0.599 | 25/45 |

</div>

<div>

| Backend | Score | Actions |
|---|---|---|
| Qwen 3B few-shot | 0.591 | 22/45 |
| Kev zero-shot | 0.583 | 17/45 |
| Qwen 3B few-shot-only | 0.580 | 16/45 |
| Kev few-shot | 0.573 | 16/45 |
| Qwen 3B contrastive | 0.563 | 20/45 |
| Cascade 1.5B → 3B, τ = 0.6, few-shot | 0.563 | 23/45 |
| Qwen 1.5B zero-shot | 0.562 | 25/45 |
| Qwen 1.5B few-shot-only | 0.562 | 16/45 |
| Kev few-shot-only | 0.544 | 12/45 |
| Qwen 1.5B few-shot | 0.531 | 22/45 |
| Qwen3-Reranker 0.6B contrastive | 0.476 | 18/45 |
| ModernBERT-large NLI zero-shot | 0.469 | 18/45 |
| Qwen 0.5B few-shot-only | 0.462 | 15/45 |
| Qwen 1.5B contrastive | 0.441 | 19/45 |
| Laya (fine-tuned) | 0.421 | 15/45 |

</div>

</div>

<div class="small" style="margin-top:6px">Councils and cascades are post-hoc from saved probabilities. Sources: <code>results/*_45.json</code>, <code>team_council_45_vs_jev.md</code>, <code>significance_45.md</code>.</div>

---

<div class="backup-tag">Backup</div>

# Open LLMs on the 45 alarms: the Qwen family

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:10px">

<div>
<div class="tbl-md">

| Model (best prompt) | Score | Actions | Runs on |
|---|---|---|---|
| Qwen 2.5 3B, zero-shot | 0.599 | 25/45 | L4 |
| Qwen 2.5 1.5B, zero-shot | 0.562 | 25/45 | L4 |
| Qwen3-Reranker 0.6B, contrastive | 0.476 | 18/45 | Apple MPS |
| ModernBERT-large NLI, zero-shot | 0.469 | 18/45 | CPU |
| Qwen 2.5 0.5B, few-shot-only | 0.462 | 15/45 | Apple MPS |
| **Council 0.5B + 3B + reranker** | **0.624** | 24/45 | post-hoc |
| Cascade 1.5B → 3B (8-alarm config) | 0.563 | 23/45 | post-hoc |

</div>
</div>

<div class="body">

• **Size:** 1.5B beats 0.5B by +0.19 (significant); 3B beats 1.5B by +0.04 (p = 0.25)<br/>
• **Council:** +0.026 over 3B alone, p = 0.10<br/>
• **Cascades:** across 12 cascades into 3B the best gain is +0.006; 3B's action-confidence AUROC is 0.25<br/>
• **Few-shot:** significantly hurts only 1.5B (−0.031, p &lt; 0.001)<br/>
• **Debiasing:** +0.09 to +0.19 at 0.5B, none at 1.5B<br/>
• **Reproducible:** 1.5B on Apple MPS vs L4: 266/270 identical decisions<br/>
• **vs the field:** Jev beats every Qwen configuration by 0.14–0.41 (Holm-corrected)

</div>

</div>

<div class="panel accent" style="margin-top:14px"><div class="body">Off-the-shelf open LLMs are a useful <b>no-training, fully local</b> option, but a 2B model built for typed decisions (Strands, 0.720) beats every Qwen configuration we tried.</div></div>

---

<div class="backup-tag">Backup</div>

# Experimental setup and tracking

<div class="tbl-md" style="margin-top:10px">

| Setting | Rule baseline | Strands (best on-prem) | Jev (best single) | Council (best overall) |
|---|---|---|---|---|
| Type | Deterministic rules | 2B typed model, zero-shot | Hosted typed API | Post-hoc average |
| Hardware | Any CPU | NVIDIA L4 24 GB | API | L4 + API |
| Latency / alarm | <1 ms | 0.46 s | 0.10 s | ~0.5 s |
| Cost / alarm | $0 | $0 | ~$0.002 | ~$0.002 |
| Peak GPU memory | — | ~4 GB | — | ~4 GB |
| **Score** | **0.691** | **0.720** | **0.766** | **0.794** |
| **Actions** | **33/45** | **31/45** | **29/45** | **35/45** |

</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:14px">
<div class="panel"><h4>What we log per run</h4><div class="body">Model config and prompt variant · per-alarm predictions and full probability distributions · weighted score and per-question breakdown · latency and device · calibration (ECE, Brier) · significance (bootstrap CIs, exact paired tests)</div></div>
<div class="panel accent"><h4>Where it lives</h4><div class="body">Structured JSON per backend in <code>results/</code>; Markdown reports (<code>significance_45.md</code>, <code>qwen_report_45.md</code>, <code>team_council_45_vs_jev.md</code>); static dashboard at <code>results/dashboard/index.html</code>.</div></div>
</div>

<div class="small" style="margin-top:10px">Single deterministic run per backend; wall-clock latency averaged over the 45 alarms. Hardware differs by backend, so compare latency within a backend, not across.</div>
