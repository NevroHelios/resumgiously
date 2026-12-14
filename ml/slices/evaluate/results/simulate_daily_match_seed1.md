# Persona simulation on the real daily_match matcher (loop check, not match quality)

300 synthetic users, 10 days, seed 1, personas {'company_only': 74, 'mixed': 226, 'drift': 91, 'level': 60, 'remote': 37, 'pay': 19, 'company': 221}.
C13 parse accuracy on the simulation's reply templates: 0.834.
Company rejections fed into user_mix: {'attribution': 0, 'naive': 171}; summed user_mix L1 they caused: {'attribution': 0.0, 'naive': 2.583}.

p@10 ranked = top 10 of the matcher's list for the current profile (profile quality); p@10 shown = the 10 not-yet-seen jobs actually shown that day.

| day | frozen ranked | attribution ranked | naive ranked | oracle ranked | frozen shown | attribution shown | naive shown | oracle shown | drift recovered (attr / naive) | company-only mix L1 (attr / naive) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.133 | 0.133 | 0.133 | 0.251 | 0.133 | 0.133 | 0.133 | 0.251 | 0.0 / 0.0 | 0.0 / 0.0 |
| 1 | 0.133 | 0.154 | 0.145 | 0.251 | 0.114 | 0.127 | 0.119 | 0.170 | 0.033 / 0.077 | 0.1683 / 0.1642 |
| 2 | 0.133 | 0.162 | 0.145 | 0.251 | 0.100 | 0.114 | 0.109 | 0.149 | 0.055 / 0.066 | 0.234 / 0.2395 |
| 3 | 0.133 | 0.166 | 0.148 | 0.251 | 0.081 | 0.095 | 0.089 | 0.124 | 0.066 / 0.088 | 0.3284 / 0.3041 |
| 4 | 0.133 | 0.174 | 0.154 | 0.251 | 0.071 | 0.084 | 0.083 | 0.099 | 0.099 / 0.132 | 0.3914 / 0.3812 |
| 5 | 0.133 | 0.174 | 0.157 | 0.251 | 0.066 | 0.079 | 0.079 | 0.087 | 0.132 / 0.176 | 0.4369 / 0.4212 |
| 6 | 0.133 | 0.180 | 0.159 | 0.251 | 0.060 | 0.081 | 0.071 | 0.082 | 0.154 / 0.198 | 0.475 / 0.4636 |
| 7 | 0.133 | 0.182 | 0.161 | 0.251 | 0.061 | 0.081 | 0.074 | 0.067 | 0.143 / 0.22 | 0.5099 / 0.4931 |
| 8 | 0.133 | 0.186 | 0.164 | 0.251 | 0.058 | 0.078 | 0.074 | 0.067 | 0.187 / 0.22 | 0.5382 / 0.5268 |
| 9 | 0.133 | 0.191 | 0.174 | 0.251 | 0.052 | 0.073 | 0.074 | 0.057 | 0.209 / 0.253 | 0.5577 / 0.5587 |

Last day, per trait (p@10 ranked):

| trait | frozen | attribution | naive | oracle |
|---|---|---|---|---|
| company | 0.127 | 0.191 | 0.174 | 0.253 |
| company_only | 0.199 | 0.253 | 0.255 | 0.273 |
| drift | 0.019 | 0.090 | 0.096 | 0.257 |
| level | 0.098 | 0.168 | 0.103 | 0.205 |
| mixed | 0.112 | 0.171 | 0.147 | 0.244 |
| pay | 0.016 | 0.053 | 0.016 | 0.063 |
| remote | 0.030 | 0.116 | 0.046 | 0.178 |

Last day, profile recovery (attribution / naive):

- company_only_dominant_changed: 0.162 / 0.176
- avoided_blocked: 0.303 / 0.303
- wrong_block: 0.037 / 0.0
- remote_set: 0.757 / 0.0
- remote_false_set: 0.0 / 0.0
- level_narrowed: 0.9 / 0.0
- hide_no_salary_set: 0.947 / 0.0
- avoided_company_shown: 0.0 / 0.0
