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
<div style="font-family:var(--serif);font-size:3.1rem;font-weight:700;color:#0f2b46;line-height:1.04;letter-spacing:-0.015em;margin-top:0.6rem">Most alarms don’t need<br/>the full LLM agent</div>
<div style="margin-top:1rem;width:72px;height:3px;background:#1f5f9e"></div>
</div>

<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:36px;margin-top:2rem">
<div class="stat"><div class="n" style="font-size:1.45rem">0.794</div><div class="l">best weighted score (council)</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">+0.10</div><div class="l">over rules, p = 0.002</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">0.46 s</div><div class="l">per alarm on-prem (Strands 2B), vs an est. 5–30 s for the agent</div></div>
<div class="stat"><div class="n" style="font-size:1.45rem">51%</div><div class="l">of alarms resolved without the agent (confidence gate)</div></div>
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
[0:10 · Bhuvi] One sentence: "We built a fast triage layer that answers routine alarms itself and only calls the expensive LLM agent when it is unsure." Then go.
-->

---

<div class="arc"><span class="on">Problem</span><span class="">Approach</span><span class="">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>01</b>The problem</div>

# Every alarm gets the most expensive answer

<div class="lead">A plant raises hundreds of alarms a day. Today each one is sent to an <b>LLM Investigator</b> agent that reads sensors, work orders and history, then writes a diagnosis.</div>

<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:28px;margin-top:40px">
<div class="stat"><div class="n">200</div><div class="l">alarms per day<br/>at one site</div></div>
<div class="stat"><div class="n">5–30 s</div><div class="l">per alarm for the<br/>LLM Investigator</div></div>
<div class="stat"><div class="n">$0.10–0.50</div><div class="l">per alarm in<br/>LLM calls</div></div>
<div class="stat dark"><div class="n">$20–100</div><div class="l">per day, and 17–100 min<br/>of agent time, every day</div></div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:44px">
<div class="panel"><h4>But most alarms are routine</h4><div class="body">A filter that needs changing or a sensor blip does not need a paragraph of LLM reasoning. Operators need six quick answers: <b>what to do, what is failing (mode and code), how urgent, whether a work order covers it, and whether it shares a root cause</b>.</div></div>
<div class="panel accent"><h4>Our question</h4><div class="body">Can a <b>sub-second typed decision model</b> answer those six questions well enough that only the <b>uncertain</b> alarms go to the LLM?</div></div>
</div>

<div class="small" style="margin-top:36px">Investigator cost, latency and the 200/day load are planning estimates for a full LLM agent; we did not run the Investigator itself on the benchmark.</div>

<!--
[0:45 · Bhuvi] Land the pain: every alarm, slow and paid. Then the turn: most alarms are routine. End on the question.
-->

---

<div class="arc"><span class="done">Problem</span><span class="on">Approach</span><span class="">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>02</b>Our approach</div>

# The Watcher: answer fast, escalate only when unsure

<div class="flow" style="margin-top:34px">
<div class="box"><div class="box-title">Alarm</div><div class="body">sensor snapshot, equipment, severity, open work orders, related alarms</div></div>
<div class="arrow">→</div>
<div class="box dark" style="flex:1.5"><div class="box-title">Watcher: typed decision model</div><div class="body">“Typed”: each question has a <b>fixed answer set</b>, and the model returns a <b>probability for each answer</b>. No text generation; under a second on-prem.</div></div>
<div class="arrow">→</div>
<div class="box" style="flex:1.3">
<div class="body"><span class="ok">Confident</span> (margin ≥ 0.5)<br/>→ resolve directly</div>
<div style="height:8px"></div>
<div class="body"><span class="mid">Unsure</span> (margin &lt; 0.5)<br/>→ escalate to the LLM Investigator</div>
</div>
</div>

<div class="label" style="margin-top:52px">The six questions, and how much each counts</div>

<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:18px;margin-top:14px">
<div class="stat"><div class="n" style="font-size:1.5rem">25%</div><div class="l"><b>Action</b><br/>ignore · keep&nbsp;watching · wake&nbsp;investigator · alert&nbsp;human</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">20%</div><div class="l"><b>Failure mode</b><br/>what is failing</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Failure code</b><br/>FC001–FC010</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Urgency</b><br/>1 routine – 5 critical</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">15%</div><div class="l"><b>Work order?</b><br/>already being handled</div></div>
<div class="stat"><div class="n" style="font-size:1.5rem">10%</div><div class="l"><b>Same root cause?</b><br/>as another alarm</div></div>
</div>

<div class="body" style="margin-top:40px;color:#5b6875"><b style="color:#0f2b46">Margin</b> = P(top answer) − P(second answer) on the action question. <b style="color:#0f2b46">Council</b> = averaging the saved probabilities of several models after the fact, at no extra inference cost.</div>

<!--
[0:40 · Bhuvi] Typed = fixed answers with probabilities, not free text. That gives us two things for free: a confidence to gate on, and models we can average.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="on">Challenge</span><span class="">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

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
<div class="panel accent" style="margin-top:14px"><div class="body">Rules (severity + state) score <b>0.691</b> in under 1 ms and get the action right <b>33/45</b> times, but they are weak on <b>what is failing</b> (failure mode 0.31). A model has to beat that, in under a second.</div></div>
</div>

</div>

<div class="small" style="margin-top:12px">Extends IBM’s AssetOpsBench with the 45-alarm suite, a pluggable <code>DecisionBackend</code> interface and one shared scorer for every model.</div>

<!--
[0:45 · Bhuvi] Rules are a strong, honest baseline: great on action, blind on diagnosis. That's the gap we're closing.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="on">Models</span><span class="">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>04</b>Design space</div>

# Why we tried so many kinds of model

<div class="lead">A plant's constraints decide which model can ship: plant data often <b>can’t leave the site</b>, every alarm must be <b>cheap</b> and <b>fast</b>, and few sites can <b>train their own models</b>.</div>

<div class="tbl-md" style="margin-top:22px">

| Family | What we ran | Why try it | On&#8209;prem | Open | No training | Latency | Score |
|---|---|---|:-:|:-:|:-:|---|---|
| Rules | severity + state | What plants use today; the anchor | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | <1 ms | 0.691 |
| Classical ML | logistic regression, boosting | Is any ML needed at all? | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="bad">✗</span> | 2–130 ms | 0.670 |
| Fine-tuned encoders | Laya, ModernBERT | Small and local, trained on 30k synthetic alarms | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="bad">✗</span> | ~0.1 s | 0.421 / 0.684 |
| Open LLMs, log-prob | Qwen 0.5–3B, reranker, NLI | Off-the-shelf, no training, runs on a laptop | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | 0.6 s (L4) | 0.599 |
| Typed open models | **Strands 2B** · Kev 0.8B (Qwen3.5-based) · jevos | Built for typed decisions, rules in the prompt | <span class="ok">✓</span> | <span class="ok">✓</span> | <span class="ok">✓</span> | **0.46 s** · 4 s · 21 s | **0.720** · 0.58 · 0.65 |
| Hosted typed API | **Jev** | Quality ceiling, but data leaves the site | <span class="bad">✗</span> | <span class="bad">✗</span> | <span class="ok">✓</span> | 0.1 s, ~$0.002 | **0.766** |

</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:34px">
<div class="panel accent"><div class="body"><b>Best fully on-prem:</b> Strands 2B, 0.720 at $0 on one L4 GPU.</div></div>
<div class="panel"><div class="body"><b>Best overall:</b> average Strands with the Jev API, 0.794. The trade is quality vs keeping data local.</div></div>
</div>

<div class="small" style="margin-top:22px">Hardware: NVIDIA L4 24 GB; Colab T4; Apple M-series (MPS, MLX); CPU for rules, classical ML, NLI and jevos (int8). Stack: PyTorch, Hugging Face Transformers, Strands SDK, OpenVINO, MLX, scikit-learn.</div>

<!--
[0:50 · Gultaj] Each row answers a deployment question. Don't read the table: point at the on-prem column, then at the two winners.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="on">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>05</b>Bottleneck → optimization</div>

# KV-cache reuse: 6.3× faster, identical decisions

<div style="display:grid;grid-template-columns:1.1fr 1fr;gap:26px 28px;margin-top:12px">

<div>
<div class="panel dark"><h4>Bottleneck: 17 forward passes per alarm</h4><div class="body">Scoring the six questions, with options shown in several orders to remove position bias, takes <b>17 prompt variants</b>. Each one re-encodes the same ~1,700-token alarm context, about 19× longer than the part that changes.</div></div>

<div class="flow" style="margin-top:14px">
<div class="box"><div class="label">Before: naive</div><div style="font-family:var(--serif);font-size:1.75rem;font-weight:700;color:#0f2b46">11.5 s</div><div class="small">per alarm, 17 full passes</div></div>
<div class="arrow">→</div>
<div class="box" style="border-color:#1f5f9e;border-width:1.5px"><div class="label" style="color:#1f5f9e">After: KV-cache reuse</div><div style="font-family:var(--serif);font-size:1.75rem;font-weight:700;color:#1f5f9e">1.8 s</div><div class="small">encode the alarm once, batch 17&nbsp;short&nbsp;suffixes</div></div>
</div>

<div style="margin-top:14px;display:flex;gap:10px;align-items:center">
<div class="stat dark" style="flex:0 0 7rem"><div class="n">6.3×</div><div class="l">faster</div></div>
<div class="body">Measured with Qwen 0.5B on Apple MPS: identical decisions and log-probs before and after. Batch size adapts to a KV-memory budget, so it fits a 16 GB Mac.</div>
</div>
</div>

<div>
<div class="panel"><h4>Second bottleneck: position bias</h4><div class="body">Small LLMs favour whichever option comes first. Fix: show the options in <b>4 cyclic orders</b> and average the probabilities per answer. Debiasing multiplies the prompts; the KV cache keeps that affordable.</div></div>

<div class="label" style="margin-top:16px">Debiasing and calibration ablations, 45 alarms, 4 prompts each</div>
<div class="tbl-md" style="margin-top:6px">

| Model | No debias | 4 orders | + calibration |
|---|---|---|---|
| Qwen 0.5B | 0.26–0.27 | 0.36–0.46 <span class="ok">▲</span> | 0.36–**0.48** <span class="ok">▲</span> |
| Qwen 1.5B | 0.53–**0.59** | 0.44–0.56 <span class="bad">▼</span> | 0.53–0.56 |

</div>
<div class="small" style="margin-top:6px">Without debiasing, 0.5B answers “ignore” on every alarm; calibration is what makes it discriminate (zero-shot 6 → 16 of 45 actions, +0.110, significant). Debiasing hurts 1.5B in 3 of 4 prompts (2 significant). No ablation beats Qwen 3B (0.599). 1.5B baselines ran on an L4, ablations on Apple MPS (cross-device check: 266/270 identical decisions).</div>
</div>

</div>

<!--
[0:50 · Nitish] Measure first: 17 prompts per alarm, each re-encoding the same 1,700 tokens. Fix: encode once, reuse the KV cache, batch the suffixes: 11.5 s to 1.8 s, identical decisions. Ablations: debiasing is essential at 0.5B and calibration adds more; at 1.5B debiasing hurts. If asked why 1.8 s isn't sub-second: Qwen is the slowest family; the cache is what made the full Qwen sweep feasible on a laptop.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="on">Optimize</span><span class="">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>06</b>Hypothesis → measurement</div>

# What we expected, and what we measured

<div class="tbl-md" style="margin-top:10px">

| Hypothesis | Change we made | Expected | Measured on 45 alarms | Held? |
|---|---|---|---|:-:|
| Typed outputs avoid slow text generation | Pointer-head models (Strands 2B) | Sub-second, $0 | 0.46 s/alarm, $0 | <span class="ok">yes</span> |
| Shared prefix removes repeated encoding | KV cache across 17 prompts | Large speedup | **6.3×**, identical decisions | <span class="ok">yes</span> |
| Rules in the prompt beat synthetic fine-tuning | Equipment profiles + decision rules | Better on real alarms | Strands **0.720** vs Laya **0.421** | <span class="ok">yes</span> |
| One head per question fixes Laya's confusion | Plain ModernBERT, 6 fixed-label heads | Better than Laya | **0.684** vs 0.421, CI &#91;+0.21, +0.32&#93; | <span class="ok">yes</span> |
| Averaging models cancels their errors | Post-hoc council, Strands + Jev | Beat the best single model | +0.10 over rules (p = 0.002); +0.03 over Jev (p = 0.16) | <span class="mid">partly</span> |
| Permutations remove position bias | 4 cyclic option orders | Higher score | +0.09 to +0.19 at 0.5B; worse at 1.5B | <span class="mid">partly</span> |
| Few-shot examples help | 8 examples in the prompt | Higher score | 8-alarm gain was leakage; on 45 only Qwen 0.5B gains | <span class="mid">partly</span> |
| Synthetic data teaches real patterns | Fine-tune on 30k synthetic alarms (Laya) | High real accuracy | 83% synthetic → **33%** real | <span class="bad">no</span> |
| A small model can route to a bigger one | 1.5B → 3B cascade on confidence | 3B quality, lower cost | 0.563, below 3B few-shot alone (0.591) | <span class="bad">no</span> |
| A confidence gate resolves most alarms | Escalate only when margin < 0.5 | 60–90% resolved | 51% resolved, 17.4% error on those | <span class="bad">no</span> |

</div>

<div class="panel accent" style="margin-top:12px"><div class="body"><b>Four held, three partly, three failed.</b> The failures taught us the most: confidence that doesn’t track correctness can’t route or gate, and synthetic data from 8 alarms can’t teach real diversity.</div></div>

<!--
[1:00 · Nitish] This is the HPML core. Don't read every row: name the four that held in one breath, then spend the time on the three that failed.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="on">Results</span><span class="">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>07</b>Results</div>

# A free council of two models scores best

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
<span>Laya (fine-tuned)</span><div class="track"><div class="fill weak" style="width:42.1%"></div></div><span>0.421</span><span>15/45</span><span>0.15 s</span>
</div>

<div class="legend" style="margin-top:10px">
<span><i style="background:#0f2b46"></i>ensemble</span>
<span><i style="background:#b7791f"></i>hosted API</span>
<span><i style="background:#1f5f9e"></i>on-prem</span>
<span><i style="background:#c4d3e3"></i>on-prem, below rules</span>
<span><i style="background:#9aa6b2"></i>rules</span>
<span style="margin-left:auto">11 of 48 runs shown · latency on different hardware, not a controlled comparison</span>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:12px">
<div class="panel accent"><div class="body"><b>Models win on diagnosis.</b> Jev's failure code 0.87 vs rules 0.60; failure mode 0.56 vs 0.31.</div></div>
<div class="panel"><div class="body"><b>Rules beat every single model on action</b> (33/45). Only councils do better: 35/45.</div></div>
<div class="panel"><div class="body"><b>Bigger open LLMs help little.</b> Qwen 0.5B → 1.5B: +0.19; 1.5B → 3B: +0.04 (p = 0.25).</div></div>
</div>

<!--
[0:55 · Gultaj] Top three: council, Jev, Strands. The story: rules are hard to beat on action; models earn their keep on diagnosis. 48 runs in total, including 16 Qwen ablations; all in results/significance_45.md and team_council_45_vs_jev.md.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="on">Proof</span><span class="">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>08</b>Validation</div>

# Significant over rules, not yet over Jev

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:26px">
<div class="stat dark"><div class="n">+0.10</div><div class="l">council vs rules<br/>95% CI [+0.04, +0.16], p = 0.002</div></div>
<div class="stat"><div class="n">+0.03</div><div class="l">council vs Jev (best single)<br/>CI [−0.01, +0.07], p = 0.16: not yet</div></div>
<div class="stat"><div class="n">266/270</div><div class="l">identical decisions, same Qwen model<br/>on Apple MPS vs NVIDIA L4</div></div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 28px;margin-top:40px">
<div class="panel"><h4>Methods</h4><div class="body"><ul>
<li><b>Held-out test set:</b> few-shot examples come only from a separate 8-alarm pool</li>
<li><b>Exact paired sign-flip tests</b> and paired bootstrap CIs; Holm correction for multiple comparisons within each family</li>
<li><b>Councils declared before scoring;</b> choosing the council by leave-one-alarm-out still gives 0.784</li>
<li><b>Rule baselines</b> as deterministic anchors: same score every run</li>
</ul></div></div>
<div class="panel accent"><h4>What the tests say</h4><div class="body"><ul>
<li>Council beats rules (p = 0.002) and Strands (p = 0.001)</li>
<li>ModernBERT beats Laya: +0.263, CI &#91;+0.21, +0.32&#93;</li>
<li>Jev beats every Qwen configuration by 0.14–0.41</li>
<li><b>Not yet separated:</b> council vs Jev (p = 0.16) and Jev vs Strands (p = 0.11). More labelled alarms would settle it</li>
</ul></div></div>
</div>

<div class="small" style="margin-top:30px">Tracking: every run saves per-alarm predictions, full probability distributions, latency and device to <code>results/*_45.json</code>, plus a static dashboard. These numbers are regenerated from those files by <code>significance_45.py</code> and <code>team_council.py --all</code>; tests pin the published values. Headline council p-values are uncorrected.</div>

<!--
[0:40 · Nitish] Be the honest one: significant against rules, not yet against Jev. That honesty is a strength with this audience.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="on">Demo</span><span class="">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>09</b>Demo · a real alarm from the test set</div>

# Typed models catch an alarm that rules and Qwen miss

<div style="display:grid;grid-template-columns:0.95fr 1.25fr;gap:26px 28px;margin-top:10px">

<div>
<div class="panel quiet" style="font-family:var(--mono);font-size:0.62rem;line-height:1.6">
<b>ALR-CH6-A03</b> · Chiller 6 · category A<br/>
"Oil pressure trending low (18 psi,<br/>informational alert)"<br/>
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
<div class="panel warn"><div class="body"><b>Why Qwen can't gate:</b> across 45 alarms, 3B is more confident when it is wrong than when it is right (AUROC 0.25). Here it is 100% sure and wrong.</div></div>
</div>

<!--
[1:00 · Amy] Read the alarm: severity 1, "informational". Rules ignore it, Qwen is 100% sure it's fine, both typed models wake the investigator. Low margin → escalated, which is right because the diagnosis needs the LLM.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="done">Demo</span><span class="on">Impact</span><span class="">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>10</b>Impact</div>

# Half the alarms can skip the LLM agent

<div style="display:grid;grid-template-columns:1fr 1.15fr;gap:26px 28px;margin-top:12px">

<div>
<div class="label">Gate on Jev’s confidence margin · 45 alarms · exploratory</div>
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
<div class="stat dark"><div class="n">51%</div><div class="l">of alarms resolved by the Watcher<br/>at margin ≥ 0.5 (≈100 of 200/day)</div></div>
<div class="stat"><div class="n">17.4%</div><div class="l">error on the resolved alarms,<br/>down from 35.6% with no gate</div></div>
<div class="stat"><div class="n">≈50%</div><div class="l">fewer calls to the LLM agent</div></div>
<div class="stat"><div class="n">$10–50</div><div class="l">per day, est., down from<br/>an est. $20–100</div></div>
</div>
<div class="panel warn" style="margin-top:14px"><div class="body"><b>Not production-ready yet:</b> 17% error is too high for safety-critical actions, the threshold was chosen on these same 45 alarms, and Jev is the hosted model. Next: an on-prem gate, calibrated, and the agent’s own error measured.</div></div>
</div>

</div>

<!--
[0:40 · Amy] Coverage and error are measured from Jev's probabilities; the dollar figures are estimates. Be explicit about the 17% error and that we expected 60–90%: it's the open problem.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="done">Demo</span><span class="done">Impact</span><span class="on">Lessons</span><span class="">Next</span></div>

<div class="kicker"><b>11</b>Lessons</div>

# What worked, and what didn't

<div style="display:grid;grid-template-columns:1fr 1fr;gap:26px 40px;margin-top:22px">
<div class="panel pos"><h4><span class="ok">Worked</span></h4><div class="body"><ul>
<li><b>Knowledge in the prompt:</b> Strands 0.720 zero-shot vs Laya 0.421 after 30k synthetic examples</li>
<li><b>One fixed-label head per question:</b> ModernBERT 0.684, 0.26 above Laya on the same encoder</li>
<li><b>Free councils:</b> averaging saved probabilities, 0.794, +0.10 over rules</li>
<li><b>Reusing the KV cache:</b> 6.3× faster with identical decisions</li>
</ul></div></div>
<div class="panel neg"><h4><span class="bad">Didn’t</span></h4><div class="body"><ul>
<li><b>Synthetic fine-tuning:</b> 83% on synthetic, 33% on real actions</li>
<li><b>Few-shot examples:</b> the 8-alarm gain was leakage (Strands 0.858 → 0.720)</li>
<li><b>Confidence cascades:</b> 0.792 on 8 alarms, 0.563 on 45</li>
<li><b>Gating on raw confidence:</b> 51% coverage, not the 60–90% we expected</li>
</ul></div></div>
</div>

<div class="panel dark" style="margin-top:34px"><div class="body" style="font-size:0.88rem"><b>Takeaway:</b> for industrial triage, <b>domain knowledge in a small typed model</b> beats more data, bigger generic LLMs and clever routing, and a free council on top gives the best score we measured.</div></div>

<!--
[0:35 · Gultaj] One line per column, then the takeaway. Don't read the lists.
-->

---

<div class="arc"><span class="done">Problem</span><span class="done">Approach</span><span class="done">Challenge</span><span class="done">Models</span><span class="done">Optimize</span><span class="done">Results</span><span class="done">Proof</span><span class="done">Demo</span><span class="done">Impact</span><span class="done">Lessons</span><span class="on">Next</span></div>

<div class="kicker"><b>12</b>What's next · who did what</div>

# Next steps, and who built what

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;margin-top:12px">
<div class="panel accent"><h4>1 · Measure the Investigator</h4><div class="body">Run the LLM agent on the same 45 alarms so the cost saving and the error trade-off are measured, not estimated.</div></div>
<div class="panel accent"><h4>2 · More labelled alarms</h4><div class="body">45 alarms can’t yet separate the council from Jev. More sites and plant types, and operator feedback as labels.</div></div>
<div class="panel accent"><h4>3 · Calibrated on-prem gate</h4><div class="body">Gate on Strands or the council instead of the hosted API, and calibrate it so the threshold carries a guaranteed error rate.</div></div>
</div>

<div class="tbl-md" style="margin-top:16px">

| Member | Built | Key files |
|---|---|---|
| **Bhuvi Ghosh** (lead) | Watcher architecture, 45-alarm benchmark, eval framework, Strands, Laya | alarm_loader.py, triage_common.py, strands_eval.py, src/laya/ |
| **Nitish Ramaraj** | Open-LLM backend (Qwen, reranker, NLI), KV cache 6.3×, debiasing, councils, cascades, significance testing | qwen_backend.py, qwen_eval.py, team_council.py, significance_45.py |
| **Gultaj Seyid** | Plain ModernBERT, classical baselines, jevos, unified decision eval, MCP end-to-end tests | bert_baseline/, classical_baseline/, decision_eval.py |
| **Amy Nyemah** | Kev 0.8B, Jev API client, Kev/Jev 45-alarm eval, selective automation | kev_backend.py, jev_eval.py, jev_selective_eval.py |

</div>

<div class="small" style="margin-top:10px">AI tools: Claude and GitHub Copilot for code and drafting; every experiment re-run and checked against ground truth (README §9).</div>

<!--
[0:30 · Amy] Three next steps, then hand to questions.
-->

---

<div style="position:absolute;inset:0;padding:2.4rem 3rem 2rem 3rem;display:flex;flex-direction:column;background:#fff">

<div style="position:absolute;left:0;top:0;bottom:0;width:10px;background:#0f2b46"></div>

<div style="margin-top:auto">
<div style="font-family:var(--serif);font-size:3.1rem;font-weight:700;color:#0f2b46;line-height:1.05">Questions</div>
<div style="margin-top:1rem;width:72px;height:3px;background:#1f5f9e"></div>
<div class="lead" style="margin-top:1.1rem;color:#5b6875">A sub-second typed model answers the routine alarms; the LLM agent only sees the ones it is unsure about.</div>
</div>

<div style="margin-top:auto;display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px 28px;border-top:1px solid #e1e6eb;padding-top:0.7rem;font-size:0.62rem;color:#5b6875">
<div><div class="label">Code</div><div style="margin-top:3px;color:#16202b">github.com/bhuvighosh3/AssetOpsBench-watcher</div></div>
<div><div class="label">Dashboard</div><div style="margin-top:3px;color:#16202b;font-size:0.56rem;white-space:nowrap">bhuvighosh3.github.io/AssetOpsBench-watcher/results/dashboard/</div></div>
<div><div class="label">Reproduce</div><div style="margin-top:3px;color:#16202b;font-family:var(--mono);font-size:0.5rem;white-space:nowrap">uv sync && PYTHONPATH=src \<br/>python src/evaluation/significance_45.py</div></div>
</div>

</div>
