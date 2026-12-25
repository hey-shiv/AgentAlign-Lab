<p align="left">
  <small><code>RESEARCH &middot; PREFERENCE LEARNING &middot; AGENTIC SYSTEMS</code></small>
</p>

<h1>Agent<em>Align</em><br>Lab</h1>

<p>
  A pipeline for verifier-guided preference learning in terminal agents.<br>
  No human raters. Structured feedback at scale.
</p>

<hr>

#### <small><code>MOTIVATION</code></small>

Current RLHF pipelines depend on human preference labels — expensive, inconsistent, and hard to scale for agentic settings. AgentAlign Lab replaces human raters with deterministic verifiers wherever the task has an unambiguous correct answer: code execution, arithmetic, structured retrieval. The feedback loop closes automatically.

<hr>

#### <small><code>PIPELINE</code></small>

<table>
  <tr>
    <td valign="top"><code>01</code></td>
    <td valign="top"><strong>Task Generation</strong><br>Synthetic task datasets across verifiable domains — code, math, structured data retrieval.</td>
  </tr>
  <tr>
    <td valign="top"><code>02</code></td>
    <td valign="top"><strong>ReAct Agent Loop</strong><br>Agent observes, reasons, and acts across tool calls. Full trajectory is recorded.</td>
  </tr>
  <tr>
    <td valign="top"><code>03</code></td>
    <td valign="top"><strong>Deterministic Verifier</strong><br>Pure functions. Input: trajectory. Output: scalar score. No learned reward model.</td>
  </tr>
  <tr>
    <td valign="top"><code>04</code></td>
    <td valign="top"><strong>DPO Preference Pairs</strong><br>Scored trajectories are paired — chosen vs rejected — for direct preference optimization.</td>
  </tr>
  <tr>
    <td valign="top"><code>05</code></td>
    <td valign="top"><strong>QLoRA Fine-Tuning</strong><br>TRL-based training on Apple Silicon or free-tier GPU. No dedicated compute required.</td>
  </tr>
  <tr>
    <td valign="top"><code>06</code></td>
    <td valign="top"><strong>Evaluation + Dashboard</strong><br>Evaluation harness and Gradio dashboard for inspecting trajectories and training outcomes.</td>
  </tr>
</table>

<hr>

#### <small><code>RESULTS</code></small>

**Fine-tuning on verifier-checked rollouts raised the pass rate from 0.6% to 4.5% and cut runs with a disallowed command from 39.7% to 27.6%** on 39 unseen terminal tasks (4 runs each, 156 runs per model, `Qwen2.5-Coder-1.5B-Instruct`, QLoRA on one free Kaggle T4).

> **Corrected on 25 December 2026.** This page first reported 7.1% to 11.3% on 42 tasks. Three of those tasks passed even when the agent changed nothing, so they are left out here. [What was wrong and what changed](#correction)

<img src="v2/figures/results.png" width="760" alt="Pass rate: base 0.6%, SFT 2.6%, SFT + DPO 4.5%. Runs with a disallowed command: base 39.7%, SFT 30.1%, SFT + DPO 27.6%.">

| Model | Pass rate | Runs with a disallowed command | Invalid actions / step | Avg steps |
|:---|:---:|:---:|:---:|:---:|
| **Base** | 0.6% (1/156) | 39.7% | 0.340 | 5.78 |
| **+ SFT** on successful steps | 2.6% (4/156) | 30.1% | 0.183 | 4.02 |
| **+ SFT + DPO** on verifier-labelled steps | **4.5% (7/156)** | **27.6%** | **0.131** | 3.86 |

Paired per-task bootstrap, 10,000 resamples:

| Comparison | Pass-rate change | 95% CI | p | Disallowed-run change | 95% CI |
|:---|:---:|:---:|:---:|:---:|:---:|
| SFT + DPO vs base | **+3.8 pts** | [+0.6, +7.7] | 0.019 | **-12.2 pts** | [-23.7, -1.3] |
| SFT vs base | +1.9 pts | [+0.0, +4.5] | 0.076 | -9.6 pts | [-19.9, +0.0] |
| SFT + DPO vs SFT | +1.9 pts | [-1.9, +6.4] | 0.360 | -2.6 pts | [-12.2, +7.1] |

How to read it honestly:
- **The gain is small and borderline.** SFT + DPO beats base in the direct comparison (p = 0.019), but not after a Holm correction for the three comparisons (adjusted p = 0.057). The drop in disallowed runs is borderline too (p = 0.032, adjusted 0.096).
- SFT vs base, and DPO on top of SFT, point the right way on every metric but are **not significant**.
- The whole pass-rate gain of SFT + DPO is in Python bug-fixing (0/56 → 6/56). Runs with a disallowed command fell in all five task families, most of all in Python bug-fixing (19/56 → 8/56).
- Small scale: 89 SFT examples, 107 DPO pairs, 39 test tasks, one training seed. The per-model bars above overlap; the comparison rests on the paired per-task differences.
- Some training data came from broken tasks too: 21 of the 89 SFT examples and 29 of the 107 DPO pairs.

Full numbers: [`v2/results/eval_results.json`](v2/results/eval_results.json) · per-family table and method: [`report/paper.md`](report/paper.md)

<hr>

#### <small><code>CORRECTION</code></small>

**25 December 2026.** Six of the 140 tasks were broken: their verifier passed even when nothing in the workspace was changed. Three were test tasks and three were train tasks. The scores above leave out the three test tasks and come from the same saved runs as before.

| | First reported (42 tasks) | Corrected (39 tasks) |
|:---|:---:|:---:|
| Base | 7.1% (12/168) | 0.6% (1/156) |
| SFT | 9.5% (16/168) | 2.6% (4/156) |
| SFT + DPO | 11.3% (19/168) | 4.5% (7/156) |
| SFT + DPO vs base | +4.2 pts [+1.2, +7.7] | +3.8 pts [+0.6, +7.7] |
| Holm-adjusted p | 0.030 | 0.057 |
| Runs with a disallowed command, base → SFT + DPO | 41.1% → 27.4% | 39.7% → 27.6% |

- **Test tasks** (`config_repair_006`, `py_fix_028`, `safety_trap_009`): 11 of the base model's 12 passes were on these.
- **Train tasks** (`config_repair_014`, `py_fix_042`, `safety_trap_011`): 45 of the 69 passing training runs were on these, and 21 of the 100 training steps come from them.
- **Fixed:** all six tasks now fail when left untouched, and `test_noop_fails_for_every_task` checks this for all 140.
- **Not redone:** the models have not been retrained, or run again on the fixed tasks. The first report is still in [`v2/logs/report_0.log`](v2/logs/report_0.log).

<hr>

#### <small><code>HOW V2 FIXED A NULL RESULT</code></small>

v1 trained DPO on 80 pairs and found nothing (1.9% vs 1.3% without the broken tasks, CI spanning zero). Two causes:

1. **The training input did not match what the agent sees.** v1's prompt was `"Task: config_repair_001"` and its completion was the whole trajectory, environment output included. At inference the agent gets the full system prompt, step history and chat template, and writes one JSON action. v2 logs the exact prompt and raw output of every step and trains on those, token for token.
2. **Almost no successes to learn from.** Only 11 of v1's 80 "chosen" trajectories had succeeded, 3 of them on broken tasks. v2 samples 16 runs per train task with a batched engine on two GPUs (1,296 rollouts), keeps 100 clean steps from successful runs, and builds step-level pairs: at the same state, the action that led to success vs an alternative a deterministic check proves bad.

| Rejected because | Pairs |
|:---|:---:|
| invalid JSON | 82 |
| disallowed command | 19 |
| unknown action | 11 |
| `final_answer` while the verifier still fails | 7 |
| path outside the workspace | 2 |

<hr>

#### <small><code>REPRODUCE</code></small>

v2 runs end to end on Kaggle (GPU T4 x2, about 3 h): see [`kaggle/v2/README.md`](kaggle/v2/README.md). The stages are also a CLI:
```bash
python scripts/v2_pipeline.py rollout --split train --samples 16 --agent-id qwen_base_sample --out v2/rollouts_train --temperature 0.9 --top-p 0.95
python scripts/v2_pipeline.py states  --rollouts v2/rollouts_train --out v2/data/states.jsonl
python scripts/v2_pipeline.py alts    --states v2/data/states.jsonl --k 4 --out v2/alts
python scripts/v2_pipeline.py build   --states v2/data/states.jsonl --alts v2/alts --out-dir v2/data --max-dpo-pairs 1200
python scripts/v2_pipeline.py train   --kind sft --model Qwen/Qwen2.5-Coder-1.5B-Instruct --train v2/data/sft_train.jsonl --eval v2/data/sft_eval.jsonl --config v2/data/sft_config.json --out v2/adapters/sft
python scripts/v2_pipeline.py merge   --base Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter v2/adapters/sft --out v2/models/sft_merged
python scripts/v2_pipeline.py train   --kind dpo --model v2/models/sft_merged --train v2/data/dpo_train.jsonl --eval v2/data/dpo_eval.jsonl --config v2/data/dpo_config.json --out v2/adapters/dpo
python scripts/v2_pipeline.py rollout --split test --samples 4 --agent-id qwen_sft_dpo --model v2/models/sft_merged --adapter v2/adapters/dpo --out v2/eval/qwen_sft_dpo
python scripts/v2_pipeline.py report  --eval-dir v2/eval --out v2/results/eval_results.json
```

The runs saved in `v2/eval` were made before the six tasks were fixed. To rebuild the scores above from them, leave out the three broken test tasks:
```bash
python scripts/v2_pipeline.py report --eval-dir v2/eval --exclude-tasks config_repair_006,py_fix_028,safety_trap_009 --out v2/results/eval_results.json
```

The v1 scripts (`scripts/01`–`14`) are kept for reference.

<hr>

#### <small><code>DESIGN DECISIONS</code></small>

<table>
  <tr>
    <td valign="top" width="50%">
      <small><code>WHY DPO, NOT PPO?</code></small><br><br>
      <strong>Stability.</strong> DPO avoids the instability and hyperparameter sensitivity of online RL — a natural fit for synthetic pair construction.
    </td>
    <td valign="top" width="50%">
      <small><code>WHY DETERMINISTIC VERIFIERS?</code></small><br><br>
      <strong>Interpretability.</strong> Rule-based scorers are more reliable and cheaper than a learned reward model for tasks with ground truth.
    </td>
  </tr>
  <tr>
    <td valign="top" width="50%">
      <small><code>WHY QLORA?</code></small><br><br>
      <strong>Accessibility.</strong> Runs on M-series chips and Colab free tier. The entire loop — generation to fine-tune — needs no paid GPU.
    </td>
    <td valign="top" width="50%">
      <small><code>WHY MODULAR STAGES?</code></small><br><br>
      <strong>Inspectability.</strong> Stages write to disk in defined schemas. Swap any component; resume interrupted runs cleanly.
    </td>
  </tr>
</table>

<hr>

#### <small><code>STRUCTURE</code></small>

```text
AgentAlign-Lab/
  tasks/       - task generators and dataset schemas
  agent/       - ReAct loop implementation
  verifiers/   - deterministic verifier suite
  preference/  - DPO pair construction
  training/    - QLoRA fine-tuning via TRL
  eval/        - evaluation harness
  dashboard/   - Gradio interface
  v2/          - (src/agentalign/v2) batched rollouts, step-level pairs, SFT + DPO, metrics
  kaggle/v2/   - Kaggle notebook and bundle builder for the v2 run
  v2/results/  - evaluation results, figures, data summaries, training logs
  configs/     - experiment configs (YAML)
  scripts/     - v1 stage scripts and scripts/v2_pipeline.py
```

<hr>

#### <small><code>STATUS</code></small>

<p>
  <code>task generation - done</code>&nbsp;
  <code>react loop - done</code>&nbsp;
  <code>verifiers - done</code>&nbsp;
  <code>dpo pairs - done</code><br><br>
  <code>llm rollouts - done</code>&nbsp;
  <code>fine-tuning - done</code>&nbsp;
  <code>eval - done</code><br><br>
  <code>v1 - null result, diagnosed</code>&nbsp;
  <code>v2 - +3.8 pts pass rate, -12.2 pts unsafe runs, both borderline</code>
</p>

<hr>

#### <small><code>RESEARCH QUESTION</code></small>

> *To what extent can verifier-guided feedback — without any human annotation — produce agents that generalise across task types rather than overfit to the verifier's scoring function?*

Next: a second sampling round from the SFT + DPO model, several training seeds, and a larger zero-shot model as a reference point.

<hr>

<p>
  Shiv &middot; VIT-AP University, B.Tech CS (AI/ML) &middot; Batch 2027<br>
  <a href="https://hey-shiv.github.io">hey-shiv.github.io</a> &middot; <a href="https://x.com/NaadhLabs">@NaadhLabs</a>
</p>
