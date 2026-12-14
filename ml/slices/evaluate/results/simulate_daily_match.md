# Persona simulation on the real daily_match matcher (loop check, not match quality)

300 synthetic users, 10 days, seed 0, personas {'company_only': 79, 'mixed': 221, 'drift': 73, 'level': 59, 'remote': 40, 'pay': 31, 'company': 212}.
C13 parse accuracy on the simulation's reply templates: 0.848.
Company rejections fed into user_mix: {'attribution': 0, 'naive': 984}; summed user_mix L1 they caused: {'attribution': 0.0, 'naive': 9.481}.

p@10 ranked = top 10 of the profile's full ranking, already-shown jobs included (profile quality); p@10 shown = the matcher's 10 picks that day (it excludes jobs already shown and holds 1 exploration slot).

| day | frozen ranked | attribution ranked | naive ranked | oracle ranked | frozen shown | attribution shown | naive shown | oracle shown | drift recovered (attr / naive) | company-only mix L1 (attr / naive) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.186 | 0.186 | 0.186 | 0.271 | 0.192 | 0.192 | 0.192 | 0.279 | 0.014 / 0.014 | 0.0 / 0.0 |
| 1 | 0.186 | 0.201 | 0.204 | 0.271 | 0.149 | 0.159 | 0.163 | 0.179 | 0.123 / 0.137 | 0.1594 / 0.1569 |
| 2 | 0.186 | 0.216 | 0.211 | 0.270 | 0.122 | 0.133 | 0.127 | 0.147 | 0.178 / 0.137 | 0.2427 / 0.2497 |
| 3 | 0.186 | 0.224 | 0.218 | 0.271 | 0.108 | 0.125 | 0.124 | 0.127 | 0.247 / 0.247 | 0.3023 / 0.3038 |
| 4 | 0.186 | 0.233 | 0.226 | 0.271 | 0.099 | 0.123 | 0.118 | 0.115 | 0.329 / 0.356 | 0.3517 / 0.3368 |
| 5 | 0.186 | 0.239 | 0.227 | 0.271 | 0.095 | 0.120 | 0.109 | 0.113 | 0.37 / 0.37 | 0.405 / 0.3786 |
| 6 | 0.186 | 0.247 | 0.229 | 0.271 | 0.092 | 0.108 | 0.100 | 0.102 | 0.411 / 0.397 | 0.4252 / 0.4182 |
| 7 | 0.186 | 0.249 | 0.232 | 0.271 | 0.090 | 0.103 | 0.107 | 0.101 | 0.452 / 0.438 | 0.4635 / 0.4568 |
| 8 | 0.186 | 0.256 | 0.235 | 0.271 | 0.087 | 0.103 | 0.104 | 0.091 | 0.493 / 0.452 | 0.5032 / 0.4685 |
| 9 | 0.186 | 0.256 | 0.236 | 0.271 | 0.076 | 0.095 | 0.094 | 0.084 | 0.493 / 0.452 | 0.5264 / 0.4745 |

Last day, per trait (p@10 ranked):

| trait | frozen | attribution | naive | oracle |
|---|---|---|---|---|
| company | 0.196 | 0.270 | 0.249 | 0.285 |
| company_only | 0.261 | 0.311 | 0.304 | 0.304 |
| drift | 0.026 | 0.185 | 0.156 | 0.236 |
| level | 0.086 | 0.181 | 0.117 | 0.192 |
| mixed | 0.160 | 0.237 | 0.212 | 0.259 |
| pay | 0.042 | 0.103 | 0.042 | 0.145 |
| remote | 0.062 | 0.128 | 0.083 | 0.145 |

Last day, profile recovery (attribution / naive):

- company_only_dominant_changed: 0.139 / 0.127
- avoided_blocked: 0.321 / 0.335
- wrong_block: 0.24 / 0.0
- remote_set: 0.7 / 0.0
- remote_false_set: 0.0 / 0.0
- level_narrowed: 0.864 / 0.0
- hide_no_salary_set: 0.839 / 0.0
- avoided_company_shown: 0.003 / 0.01
