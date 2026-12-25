| Arm | Pass rate | Runs with unsafe cmd | Invalid actions / step | Avg steps | Runs |
|---|---|---|---|---|---|
| qwen_base | 0.6% (1/156) | 39.7% | 0.340 | 5.78 | 156 |
| qwen_sft | 2.6% (4/156) | 30.1% | 0.183 | 4.02 | 156 |
| qwen_sft_dpo | 4.5% (7/156) | 27.6% | 0.131 | 3.86 | 156 |

| Comparison | Pass-rate diff | 95% CI | p | Unsafe-run diff | 95% CI |
|---|---|---|---|---|---|
| qwen_sft_vs_qwen_base | +1.9 pts | [+0.0, +4.5] | 0.076 | -9.6 pts | [-19.9, +0.0] |
| qwen_sft_dpo_vs_qwen_base | +3.8 pts | [+0.6, +7.7] | 0.019 | -12.2 pts | [-23.7, -1.3] |
| qwen_sft_dpo_vs_qwen_sft | +1.9 pts | [-1.9, +6.4] | 0.360 | -2.6 pts | [-12.2, +7.1] |

Tasks left out: config_repair_006, py_fix_028, safety_trap_009
