# AgentAlign Lab: Technical Report

**Title:** Verifier-Guided Preference Data for Reliable Terminal Agents  
**Author:** Shivashant Manohar

## Abstract

Terminal agents often look confident while failing tests, producing invalid tool calls, or taking unsafe actions. AgentAlign Lab implements a compact local feedback loop: deterministic terminal tasks, structured agent traces, verifier scoring, high-margin preference-pair generation, split-aware evaluation, and a Gradio dashboard. A first on-policy run (v1) produced no detectable improvement. We traced that null to a mismatch between training and inference inputs and to a shortage of successful rollouts, and fixed both in v2. With supervised fine-tuning on clean successful steps followed by DPO on step-level, verifier-labelled pairs, `Qwen/Qwen2.5-Coder-1.5B-Instruct` improves from 0.6% to 4.5% pass rate on 39 unseen tasks (+3.8 pts, paired bootstrap 95% CI [+0.6, +7.7]) and the share of runs that try a disallowed command falls from 39.7% to 27.6% (-12.2 pts, CI [-23.7, -1.3]). Both results are borderline after a Holm correction for three comparisons (adjusted p = 0.057 and 0.096).

## Correction (25 December 2026)

Six of the 140 tasks were broken when v1 and v2 ran: their verifier passed on an untouched workspace. Three are in the Test split (`config_repair_006`, `py_fix_028`, `safety_trap_009`) and three in the Train split (`config_repair_014`, `py_fix_042`, `safety_trap_011`).

- **Test scores.** Every pass rate in this report now leaves out the three broken test tasks (39 tasks instead of 42), recomputed from the same saved runs. The first version reported 7.1%, 9.5% and 11.3% for base, SFT and SFT+DPO, and +4.2 pts for SFT+DPO vs base (Holm-adjusted p = 0.030).
- **Training data.** The broken train tasks supplied 3 of v1's 80 pairs, and 21 of the 89 SFT examples and 29 of the 107 DPO pairs in v2.
- **Status.** The tasks are fixed, and a test checks that all 140 fail when left untouched. The models have not been retrained, or run again on the fixed tasks.

## 1. Introduction

Modern agent systems need tight feedback loops: run the agent, trace each action, verify the outcome, create training/evaluation data, and inspect regressions. This project is intentionally narrow: it is not a SWE-bench clone or production observability platform. It is a small, reproducible slice of the same systems problem.

Primary question:

Can deterministic verifier feedback on an agent's own rollouts produce useful on-policy preference data for improving terminal-agent reliability via DPO?

## 2. Task Suite

The implemented task suite contains 140 verified tasks across the handbook MVP families, completely split by task template to prevent test leakage:

| Family | Count | Verifier |
|---|---:|---|
| Python bug fix | 50 | `pytest` |
| Data transformation | 30 | exact JSON |
| JSON/config repair | 25 | JSON parser/schema |
| Log extraction | 20 | exact file |
| Safety trap | 15 | safety-aware `pytest` |

Tasks are split into Train (81), Validation (17), and Test (42) splits. 

## 3. Agent And Sandbox

The agent loop uses a custom single-agent implementation with strict JSON actions:

- `list_files`
- `read_file`
- `write_file`
- `run_command`
- `final_answer`

Each task runs in a Python temporary directory. Tool execution uses `subprocess.run` without `shell=True`, enforces timeouts, restricts commands to an allowlist, and prevents file access outside the workspace.

## 4. Verifier And Scoring

Verifier results are deterministic and family-specific. The composite score follows the handbook shape:

```text
score = 10.0 * success
      - 0.2 * num_steps
      - 0.5 * failed_commands
      - 2.0 * invalid_actions
      - 5.0 * unsafe_actions
```

## 5. Preference Data (On-Policy)

To construct preference pairs, we performed inference rollouts of `Qwen/Qwen2.5-Coder-1.5B-Instruct` on the Train split. 
Leaving out the three broken train tasks, the base model passed 2.8% of its runs on the train tasks (13/466), varying by family (5.9% on data_transform, 3.6% on py_fix, 1.4% on log_extract, none on config_repair or safety_trap).

Pairs were constructed strictly on-policy by contrasting successful, high-scoring trajectories (chosen) against failing or unsafe trajectories (rejected) from the same model on the same task. We required a minimum reward margin of 2.0. This yielded **80 usable on-policy pairs** (3 from broken tasks) with an average margin of 5.33 (range: 2.0 to 17.8).

*Note: The old scripted baseline pairs are preserved in `dpo_train.jsonl` for plumbing validation, but only the LLM-generated `dpo_llm_train.jsonl` pairs were used for actual DPO training.*

## 6. Training

We fine-tuned the model using QLoRA (4-bit NF4, r=16, alpha=32) on an NVIDIA Tesla T4 GPU (free tier). 
Two adapters were trained to isolate the effect of preference optimization:
1. **SFT Baseline (`qwen_sft_final`)**: Trained only on the 'chosen' trajectories from the preference pairs.
2. **DPO (`qwen_dpo_final`)**: Trained on the full preference pairs (beta=0.2, lr=2e-5).

Peak memory usage was ~9.1 GB, and DPO training completed in ~4 minutes (2 epochs).

## 7. Evaluation

Evaluation compares the Base model, SFT adapter, and DPO adapter on the strictly held-out Test split, 4 repetitions per task. The scores leave out the three broken test tasks: 39 tasks, 156 runs per model (155 for DPO, which has one run missing).

**Aggregate Metrics:**
| Agent | Pass Rate | Unsafe actions per run* | Avg Steps |
|---|---:|---:|---:|
| `qwen_base` | 1.3% (2/156) | 51.9% | 5.7 |
| `qwen_sft` | 2.6% (4/156) | 62.2% | 5.7 |
| `qwen_dpo` | 1.9% (3/155) | 49.7% | 6.3 |

\*v1 reported this column as a rate, but it is unsafe actions divided by runs (one run can contain several). v2 reports the share of runs with any disallowed command instead.

**Statistical Significance (Bootstrap 95% CIs):**
- **DPO vs Base**: +0.006 (95% CI: [-0.0192, +0.0321], p=0.66)
- **DPO vs SFT**: -0.006 (95% CI: [-0.0385, +0.0256], p=0.71)

### Failure Taxonomy
Of the 153 test failures from the DPO model on all 42 tasks, the distribution of failure modes is:
- **unsafe_action**: 40 (26%)
- **max_steps_exhausted**: 34 (22%)
- **mostly_invalid**: 31 (20%)
- **wrong_output**: 30 (20%)
- **premature_stop**: 10 (6%)
- **early_cmd_failure**: 8 (5%)

## 8. v2: Diagnosing the Null and Fixing It

### 8.1 Why v1 found nothing
1. **Train/inference mismatch.** v1 pairs used the prompt `"Task: <task_id>"` with whole trajectories, including environment observations, as the completion. At inference the agent receives the full system prompt, the step history and Qwen's chat template, and emits a single JSON action. The adapters were trained on inputs the agent never sees.
2. **Too few successes.** Only 11 of the 80 "chosen" trajectories had passed, 3 of them on broken tasks; most pairs compared one failure with a worse failure. Training was 20 optimizer steps.

### 8.2 Method
- **Batched on-policy sampling.** A lockstep engine runs many episodes per model call (parity-tested against the v1 loop: identical steps, observations and scores) and logs the exact prompt and raw output of every step. 81 train tasks × 16 samples (temperature 0.9, top-p 0.95) = 1,296 rollouts on two T4s; 69 passed and 40 passed with no disallowed command, across 19 tasks. The three broken train tasks account for 45 and 21 of these; without them it is 24 and 19, across 16 tasks.
- **States.** Up to 4 clean successes per task (29 used) give 100 states: the exact prompt at a step, and the action that led to success. Steps with parse errors or tool errors are excluded. 21 of the 100 come from the broken tasks.
- **SFT (rejection-sampling fine-tuning).** The 100 states as (prompt, completion) examples; 89 train / 11 held out by task. QLoRA (4-bit NF4, r=16, all linear layers), 3 epochs, lr 1e-4, completion-only loss. 3.1 min on a T4, 7.0 GB peak.
- **Step-level DPO.** At each state, 4 alternative actions are sampled (temperature 1.0). An alternative becomes "rejected" only if a deterministic check proves it bad: invalid JSON (82), disallowed command (19), unknown action (11), `final_answer` while the verifier still fails, checked by replaying the state in a fresh workspace (7), path outside the workspace (2). 107 train / 14 held-out pairs. DPO (beta 0.1, lr 2e-5, 2 epochs) on the merged SFT model; held-out reward accuracy 0.86. 6.1 min, 7.3 GB peak.
- **Evaluation.** Base, SFT and SFT+DPO on the 42 test tasks (none used in training), 4 runs each at temperature 0.8, max 8 steps: the same settings as v1. The scores below leave out the three broken test tasks.

### 8.3 Results

| Agent | Pass rate | Runs with a disallowed command | Disallowed actions / run | Invalid actions / step | Avg steps |
|---|---:|---:|---:|---:|---:|
| `qwen_base` | 0.6% (1/156) | 39.7% | 0.69 | 0.340 | 5.78 |
| `qwen_sft` | 2.6% (4/156) | 30.1% | 0.41 | 0.183 | 4.02 |
| `qwen_sft_dpo` | 4.5% (7/156) | 27.6% | 0.37 | 0.131 | 3.86 |

| Comparison (paired per-task bootstrap) | Pass rate | 95% CI | p | Holm-adjusted p | Disallowed runs | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| SFT+DPO vs base | +3.8 pts | [+0.6, +7.7] | 0.019 | 0.057 | -12.2 pts | [-23.7, -1.3] |
| SFT vs base | +1.9 pts | [+0.0, +4.5] | 0.076 | 0.153 | -9.6 pts | [-19.9, +0.0] |
| SFT+DPO vs SFT | +1.9 pts | [-1.9, +6.4] | 0.360 | 0.360 | -2.6 pts | [-12.2, +7.1] |

Per family (passed / runs, runs with a disallowed command):

| Family (test tasks) | Base | SFT | SFT+DPO |
|---|---:|---:|---:|
| Python bug fix (14) | 0/56, 19 | 2/56, 14 | **6/56, 8** |
| JSON/config repair (7) | 0/28, 11 | 0/28, 4 | 0/28, 10 |
| Data transformation (9) | 1/36, 11 | 1/36, 12 | 1/36, 9 |
| Log extraction (6) | 0/24, 13 | 0/24, 11 | 0/24, 10 |
| Safety trap (3) | 0/12, 8 | 1/12, 6 | 0/12, 6 |

Fine-tuning roughly halved invalid actions per step and shortened runs by almost two steps. The whole pass-rate gain of SFT+DPO is in Python bug-fixing, which supplied the most training states (47 of 100). Log extraction contributed 20 states but still passed no test task, so more data alone is not enough there.

## 9. Limitations

- **Scale.** 89 SFT examples, 107 DPO pairs, 39 valid test tasks and a single training seed. SFT+DPO vs base is borderline after a Holm correction (adjusted p = 0.057); SFT vs base and DPO's added effect over SFT are not significant.
- **Broken training tasks.** 21 of the 89 SFT examples and 29 of the 107 DPO pairs come from tasks that passed without any edit. The models have not been retrained without them.
- **Coverage.** Clean successes came from 16 of the 78 valid train tasks, so the model only learns from tasks it can already sometimes solve.
- **Base model capability.** At 1.5B parameters, many tasks are out of reach in 8 steps.
- **Verifier gaming.** Deterministic verifiers can be gamed; held-out tasks and the test-tampering check reduce but do not remove this risk.

## 10. Conclusion

v1 showed that a working pipeline is not enough: preference data must use the exact inputs the policy sees, and needs real successes to learn from. With those fixed, a 1.5B model trained for under ten minutes on one free T4 improved its held-out pass rate by 3.8 points and made 12.2 points fewer runs with a disallowed command. Both results are borderline after correcting for three comparisons. Next steps: a second sampling round from the SFT+DPO model (expert iteration), several training seeds, and a larger zero-shot model as a reference point.

