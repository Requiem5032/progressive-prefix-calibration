# Epidemic-window results

Fits: 800; failed (non-finite or > 100x the largest observed value): 0

## Median errors over 20 windows

| Model | Method | 1/2 obs | 1/2 rem | 1/2 win | 2/3 obs | 2/3 rem | 2/3 win | 5/6 obs | 5/6 rem | 5/6 win | 1 obs | 1 rem | 1 win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 0.033 | 4.862 | 2.430 | 0.038 | 0.631 | 0.231 | 0.054 | 0.160 | 0.058 | 0.046 | nan | 0.046 |
| plain | CNN | 0.032 | 4.518 | 2.302 | 0.038 | 1.043 | 0.381 | 0.040 | 0.209 | 0.068 | 0.047 | nan | 0.047 |
| plain | GRU | 0.027 | 4.116 | 2.075 | 0.035 | 0.909 | 0.328 | 0.036 | 0.122 | 0.061 | 0.032 | nan | 0.032 |
| plain | Transformer | 0.026 | 4.464 | 2.274 | 0.030 | 0.686 | 0.249 | 0.041 | 0.246 | 0.072 | 0.032 | nan | 0.032 |
| plain | FNN | 0.027 | 4.249 | 2.166 | 0.027 | 0.996 | 0.365 | 0.048 | 0.229 | 0.086 | 0.046 | nan | 0.046 |
| climate | MS | 0.028 | 4.863 | 2.439 | 0.029 | 1.839 | 0.633 | 0.028 | 0.516 | 0.147 | 0.036 | nan | 0.036 |
| climate | CNN | 0.032 | 4.383 | 2.233 | 0.040 | 1.628 | 0.582 | 0.042 | 0.254 | 0.068 | 0.031 | nan | 0.031 |
| climate | GRU | 0.026 | 4.042 | 2.062 | 0.035 | 0.852 | 0.309 | 0.036 | 0.202 | 0.061 | 0.034 | nan | 0.034 |
| climate | Transformer | 0.026 | 4.202 | 2.141 | 0.028 | 0.968 | 0.343 | 0.040 | 0.238 | 0.069 | 0.033 | nan | 0.033 |
| climate | FNN | 0.028 | 4.250 | 2.165 | 0.028 | 0.832 | 0.335 | 0.040 | 0.239 | 0.067 | 0.045 | nan | 0.045 |

## Window error: mean and max over 20 windows

| Model | Method | 1/2 mean | 1/2 max | 2/3 mean | 2/3 max | 5/6 mean | 5/6 max | 1 mean | 1 max |
|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 4.163 | 13.78 (Managua 2019--20) | 0.588 | 3.10 (San Luis Potosí 2020--21) | 0.227 | 1.87 (Argentina 2023--24) | 0.156 | 1.24 (Argentina 2023--24) |
| plain | CNN | 3.944 | 15.38 (São Paulo 2023--24) | 1.432 | 6.77 (Argentina 2023--24) | 0.398 | 3.49 (Argentina 2023--24) | 0.120 | 1.11 (Argentina 2023--24) |
| plain | GRU | 3.130 | 16.64 (Managua 2019--20) | 1.143 | 4.49 (Argentina 2023--24) | 0.387 | 3.40 (Argentina 2023--24) | 0.118 | 1.11 (Argentina 2023--24) |
| plain | Transformer | 3.772 | 13.85 (São Paulo 2023--24) | 1.120 | 5.81 (Argentina 2023--24) | 0.295 | 3.53 (Argentina 2023--24) | 0.121 | 1.13 (Argentina 2023--24) |
| plain | FNN | 3.298 | 11.94 (São Paulo 2023--24) | 1.028 | 5.52 (Argentina 2023--24) | 0.404 | 3.53 (Argentina 2023--24) | 0.121 | 1.11 (Argentina 2023--24) |
| climate | MS | 4.480 | 25.70 (Argentina 2023--24) | 1.445 | 10.74 (São Paulo 2023--24) | 0.255 | 1.82 (Argentina 2023--24) | 0.124 | 1.10 (Argentina 2023--24) |
| climate | CNN | 3.806 | 15.18 (São Paulo 2023--24) | 1.153 | 6.15 (Argentina 2023--24) | 0.400 | 3.49 (Argentina 2023--24) | 0.118 | 1.10 (Argentina 2023--24) |
| climate | GRU | 2.638 | 7.60 (São Paulo 2023--24) | 1.121 | 4.31 (Argentina 2023--24) | 0.393 | 3.32 (Argentina 2023--24) | 0.216 | 2.33 (Argentina 2023) |
| climate | Transformer | 3.712 | 13.36 (São Paulo 2023--24) | 1.103 | 5.71 (Argentina 2023--24) | 0.296 | 3.49 (Argentina 2023--24) | 0.120 | 1.11 (Argentina 2023--24) |
| climate | FNN | 3.303 | 11.52 (São Paulo 2023--24) | 1.110 | 5.34 (Argentina 2023--24) | 0.409 | 3.49 (Argentina 2023--24) | 0.123 | 1.11 (Argentina 2023--24) |

## Window error: networks vs the baseline (same model)

Beats the baseline per prefix | best of five per prefix | windows < 0.1 per prefix

- plain MS: beats [0, 0, 0, 0], best [5, 14, 6, 2], <0.1 [0, 5, 12, 12]
- plain CNN: beats [13, 5, 13, 18], best [2, 1, 6, 9], <0.1 [1, 4, 11, 14]
- plain GRU: beats [12, 5, 14, 16], best [9, 2, 5, 8], <0.1 [2, 6, 12, 14]
- plain Transformer: beats [14, 5, 13, 15], best [1, 2, 3, 0], <0.1 [2, 5, 11, 14]
- plain FNN: beats [15, 6, 11, 18], best [3, 1, 0, 1], <0.1 [1, 4, 10, 14]
- climate MS: beats [0, 0, 0, 0], best [7, 8, 8, 8], <0.1 [2, 3, 9, 14]
- climate CNN: beats [10, 10, 11, 12], best [2, 2, 4, 7], <0.1 [1, 5, 11, 14]
- climate GRU: beats [13, 12, 12, 11], best [8, 6, 4, 4], <0.1 [2, 6, 12, 14]
- climate Transformer: beats [10, 11, 12, 11], best [2, 1, 3, 0], <0.1 [2, 5, 11, 14]
- climate FNN: beats [11, 11, 12, 10], best [1, 3, 1, 1], <0.1 [1, 5, 11, 14]

Best of all ten (method x model) per prefix: CNN: [0, 0, 3, 3]; CNN clim: [2, 1, 1, 3]; FNN: [1, 0, 0, 1]; FNN clim: [0, 1, 0, 1]; GRU: [2, 0, 2, 2]; GRU clim: [4, 2, 2, 2]; MS: [3, 9, 2, 0]; MS clim: [6, 5, 6, 8]; Transformer: [0, 1, 1, 0]; Transformer clim: [2, 1, 3, 0]

## Remaining-week error ratio network/baseline, and window ratios

- plain CNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.71, 2.19, 0.95
- plain GRU median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.43, 1.72, 0.71
- plain Transformer median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.55, 1.64, 1.05
- plain FNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.58, 1.43, 0.95
- climate CNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.90, 1.12, 0.87
- climate GRU median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.65, 0.81, 0.69
- climate Transformer median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 1.04, 0.91, 0.84
- climate FNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.81, 0.89, 0.82

## Training

- plain MS: no epoch loop (MATLAB trust-region fits)
- plain CNN: stopped 3 [('Argentina 2023', '5/6'), ('Laos 2017', '1/2'), ('San Luis Potosí 2020--21', '2/3')]; capped epochs 15; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 5321
- plain GRU: stopped 3 [('Argentina 2023', '1/2'), ('Argentina 2023', '2/3'), ('Argentina 2023', '5/6')]; capped epochs 15; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 5716
- plain Transformer: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 1919
- plain FNN: stopped 2 [('Argentina 2023', '5/6'), ('San Luis Potosí 2020--21', '1/2')]; capped epochs 10; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 4634
- climate MS: no epoch loop (MATLAB trust-region fits)
- climate CNN: stopped 1 [('Argentina 2023', '5/6')]; capped epochs 5; best epoch <50: 0/80; best epoch >=900: 80/80; max steps of one epoch's solve 5137
- climate GRU: stopped 6 [('Argentina 2023', '1/2'), ('Argentina 2023', '2/3'), ('Argentina 2023', '5/6'), ('Argentina 2023', '1'), ('Laos 2017', '1/2'), ('Laos 2017', '1')]; capped epochs 30; best epoch <50: 0/80; best epoch >=900: 74/80; max steps of one epoch's solve 6497
- climate Transformer: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 77/80; max steps of one epoch's solve 1760
- climate FNN: stopped 2 [('Argentina 2023', '2/3'), ('Argentina 2023', '5/6')]; capped epochs 10; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 4299

## Parameters (whole window)

- climate Lambda_base MS: <1e-3 in 0/20, median 1.54, min 0.02, max 2
- climate Lambda_base CNN: <1e-3 in 8/20, median 0.0011, min 7.8e-05, max 0.018
- climate Lambda_base GRU: <1e-3 in 8/20, median 0.00113, min 7.2e-05, max 0.026
- climate Lambda_base Transformer: <1e-3 in 7/20, median 0.00129, min 0.00013, max 0.019
- climate Lambda_base FNN: <1e-3 in 6/20, median 0.0016, min 8.8e-05, max 0.022
- climate c_M MS: <1e-3 in 1/20, median 0.0101, min 0.001, max 0.097
- climate c_M CNN: <1e-3 in 20/20, median 4.98e-05, min 1.5e-05, max 0.00025
- climate c_M GRU: <1e-3 in 20/20, median 4.81e-05, min 1.8e-05, max 0.00024
- climate c_M Transformer: <1e-3 in 20/20, median 5.49e-05, min 2.3e-05, max 0.00023
- climate c_M FNN: <1e-3 in 19/20, median 7.8e-05, min 1e-05, max 0.009

## Average rank over 20 windows (1 = lowest error among the five methods, same model)

| Model | Method | 1/2 obs | 1/2 rem | 1/2 win | 2/3 obs | 2/3 rem | 2/3 win | 5/6 obs | 5/6 rem | 5/6 win | 1 obs | 1 rem | 1 win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 2.95 | 3.65 | 3.70 | 3.30 | 2.00 | 2.05 | 3.80 | 3.35 | 3.55 | 4.35 | nan | 4.35 |
| plain | CNN | 3.00 | 3.45 | 3.45 | 3.45 | 3.55 | 3.55 | 2.35 | 2.55 | 2.40 | 1.95 | nan | 1.95 |
| plain | GRU | 3.10 | 2.15 | 2.15 | 2.50 | 2.95 | 2.95 | 2.60 | 2.55 | 2.40 | 2.35 | nan | 2.35 |
| plain | Transformer | 3.40 | 3.10 | 3.10 | 3.75 | 3.35 | 3.40 | 3.50 | 3.35 | 3.40 | 3.90 | nan | 3.90 |
| plain | FNN | 2.55 | 2.65 | 2.60 | 2.00 | 3.15 | 3.05 | 2.75 | 3.20 | 3.25 | 2.45 | nan | 2.45 |
| climate | MS | 2.10 | 3.30 | 3.20 | 2.15 | 3.15 | 3.20 | 2.25 | 3.20 | 3.35 | 3.20 | nan | 3.20 |
| climate | CNN | 3.15 | 3.95 | 4.00 | 3.35 | 3.35 | 3.35 | 2.75 | 2.75 | 2.65 | 2.10 | nan | 2.10 |
| climate | GRU | 3.75 | 1.85 | 1.85 | 2.85 | 2.45 | 2.40 | 2.80 | 2.90 | 2.90 | 2.55 | nan | 2.55 |
| climate | Transformer | 3.40 | 3.20 | 3.20 | 3.85 | 3.40 | 3.40 | 4.25 | 3.05 | 3.20 | 4.15 | nan | 4.15 |
| climate | FNN | 2.60 | 2.70 | 2.75 | 2.80 | 2.65 | 2.65 | 2.95 | 3.10 | 2.90 | 3.00 | nan | 3.00 |

## Cost (per window, all four prefixes together)

| Method | Evals plain (M) | Evals climate (M) | Time plain (h) | Time climate (h) | Run plain (h) | Run climate (h) |
|---|---|---|---|---|---|---|
| MS | -- | -- | 0.56 | 2.31 | 11.3 | 46.2 |
| CNN | 1.05 | 1.02 | 0.27 | 0.44 | 2.0 | 3.6 |
| GRU | 1.19 | 1.04 | 0.31 | 0.46 | 2.0 | 3.8 |
| Transformer | 1.19 | 0.83 | 0.30 | 0.38 | 2.4 | 2.6 |
| FNN | 1.00 | 0.91 | 0.25 | 0.40 | 1.8 | 3.0 |

## Climate-forced vs plain (window error)

- MS: 1/2: lower 13, higher 7, median ratio 0.720; 2/3: lower 7, higher 13, median ratio 1.705; 5/6: lower 11, higher 9, median ratio 0.968; 1: lower 18, higher 2, median ratio 0.838
- CNN: 1/2: lower 11, higher 9, median ratio 1.000; 2/3: lower 13, higher 7, median ratio 0.996; 5/6: lower 11, higher 9, median ratio 1.000; 1: lower 14, higher 6, median ratio 0.999
- GRU: 1/2: lower 16, higher 4, median ratio 0.972; 2/3: lower 16, higher 4, median ratio 0.983; 5/6: lower 11, higher 9, median ratio 0.999; 1: lower 12, higher 8, median ratio 0.999
- Transformer: 1/2: lower 14, higher 6, median ratio 0.990; 2/3: lower 9, higher 11, median ratio 1.008; 5/6: lower 13, higher 7, median ratio 0.982; 1: lower 14, higher 6, median ratio 0.994
- FNN: 1/2: lower 11, higher 9, median ratio 0.998; 2/3: lower 12, higher 8, median ratio 0.995; 5/6: lower 11, higher 9, median ratio 0.998; 1: lower 12, higher 8, median ratio 0.999

MS window error per window, plain -> climate, by ratio:

- 1/2: Laos 2017 0.693->0.063; San Luis Potosí 2019--20 12.832->1.410; Honduras 2024 8.226->1.220; Malaysia 2016--17 0.185->0.057; Laos 2018--19 8.654->3.506; São Paulo 2023--24 4.466->1.837; Managua 2022 2.400->1.366; Malaysia 2019--20 0.766->0.441; Managua 2019--20 13.781->8.271; Valle del Cauca 2019--20 10.371->7.247; São Paulo 2018--19 0.494->0.367; Singapore 2020--21 0.294->0.241; Singapore 2015--16 2.461->2.251; San Luis Potosí 2020--21 2.664->3.533; Argentina 2023 2.592->6.016; Argentina 2023--24 9.076->25.704; Piura 2017 0.632->2.627; Piura 2022--23 1.877->8.257; Honduras 2019--20 0.332->5.533; Valle del Cauca 2015--16 0.457->9.649
- 2/3: Managua 2022 0.237->0.046; Singapore 2015--16 0.128->0.028; Laos 2018--19 0.863->0.208; San Luis Potosí 2019--20 0.661->0.209; San Luis Potosí 2020--21 3.099->1.443; Laos 2017 0.195->0.092; Argentina 2023 0.900->0.536; Managua 2019--20 0.153->0.166; São Paulo 2018--19 1.147->1.248; Argentina 2023--24 1.710->1.867; Honduras 2024 0.283->0.656; Singapore 2020--21 0.147->0.507; Piura 2022--23 0.385->2.804; São Paulo 2023--24 1.462->10.740; Valle del Cauca 2015--16 0.057->0.611; Piura 2017 0.015->0.184; Honduras 2019--20 0.225->2.989; Valle del Cauca 2019--20 0.067->1.608; Malaysia 2016--17 0.019->1.969; Malaysia 2019--20 0.007->0.985
- 5/6: Laos 2018--19 0.435->0.060; São Paulo 2018--19 0.079->0.028; Malaysia 2019--20 0.013->0.008; Argentina 2023 0.655->0.442; San Luis Potosí 2020--21 0.307->0.232; Valle del Cauca 2019--20 0.031->0.027; São Paulo 2023--24 0.254->0.233; Managua 2019--20 0.192->0.178; Honduras 2024 0.049->0.045; Piura 2017 0.009->0.009; Argentina 2023--24 1.873->1.816; Laos 2017 0.024->0.024; San Luis Potosí 2019--20 0.196->0.224; Managua 2022 0.029->0.042; Singapore 2015--16 0.047->0.081; Singapore 2020--21 0.040->0.115; Honduras 2019--20 0.163->0.549; Malaysia 2016--17 0.055->0.202; Valle del Cauca 2015--16 0.035->0.187; Piura 2022--23 0.061->0.591
- 1: Laos 2018--19 0.161->0.051; São Paulo 2018--19 0.047->0.022; Honduras 2024 0.045->0.027; San Luis Potosí 2020--21 0.198->0.119; Malaysia 2019--20 0.008->0.005; Honduras 2019--20 0.122->0.081; Argentina 2023 0.601->0.444; Valle del Cauca 2019--20 0.043->0.033; Managua 2019--20 0.186->0.152; São Paulo 2023--24 0.130->0.107; Managua 2022 0.027->0.023; Argentina 2023--24 1.235->1.096; Laos 2017 0.021->0.020; San Luis Potosí 2019--20 0.143->0.136; Piura 2017 0.009->0.009; Piura 2022--23 0.057->0.056; Singapore 2020--21 0.024->0.024; Singapore 2015--16 0.025->0.025; Malaysia 2016--17 0.010->0.010; Valle del Cauca 2015--16 0.034->0.039

MS remaining-week error, climate vs plain:

- 1/2: lower 13, higher 7, median ratio 0.725
- 2/3: lower 7, higher 13, median ratio 2.138
- 5/6: lower 7, higher 13, median ratio 2.125

## Climate benefit vs descriptors (MS, prefix 1/2, window error)

| Descriptor | rho (20 windows) | p | rho (10 locations) | p |
|---|---|---|---|---|
| plain | -0.29 | 0.202 | -0.12 | 0.754 |
| peak_week | -0.41 | 0.075 | -0.28 | 0.431 |
| length | +0.01 | 0.982 | +0.02 | 0.949 |
| T_mean | -0.27 | 0.243 | -0.27 | 0.457 |
| T_range | -0.06 | 0.816 | -0.24 | 0.510 |
| dT27 | +0.28 | 0.225 | +0.26 | 0.481 |
| R_mean | -0.14 | 0.558 | -0.05 | 0.891 |
| R_range | +0.02 | 0.924 | +0.09 | 0.806 |
| corr_T | +0.50 | 0.022 | +0.43 | 0.229 |
| corr_R | -0.02 | 0.926 | -0.08 | 0.834 |

## Climate benefit vs descriptors (MS, prefix 1, window error)

| Descriptor | rho (20 windows) | p | rho (10 locations) | p |
|---|---|---|---|---|
| plain | -0.41 | 0.070 | -0.39 | 0.259 |
| peak_week | -0.27 | 0.249 | -0.53 | 0.121 |
| length | +0.00 | 0.999 | -0.22 | 0.544 |
| T_mean | +0.19 | 0.415 | +0.18 | 0.630 |
| T_range | -0.46 | 0.041 | -0.53 | 0.123 |
| dT27 | -0.21 | 0.367 | -0.21 | 0.558 |
| R_mean | +0.40 | 0.083 | +0.31 | 0.388 |
| R_range | +0.17 | 0.497 | +0.08 | 0.838 |
| corr_T | -0.09 | 0.712 | -0.08 | 0.838 |
| corr_R | -0.09 | 0.697 | -0.14 | 0.698 |

Per-window descriptors (whole window): Argentina 2023: T_range 21.7, T_mean 16.2, ratio 0.74; Argentina 2023--24: T_range 20.7, T_mean 18.1, ratio 0.89; Honduras 2019--20: T_range 6.4, T_mean 22.6, ratio 0.67; Honduras 2024: T_range 9.4, T_mean 22.7, ratio 0.60; Malaysia 2016--17: T_range 2.3, T_mean 24.3, ratio 1.05; Malaysia 2019--20: T_range 1.8, T_mean 24.2, ratio 0.62; Laos 2017: T_range 6.0, T_mean 25.8, ratio 0.93; Laos 2018--19: T_range 12.8, T_mean 25.9, ratio 0.32; Singapore 2015--16: T_range 2.2, T_mean 26.7, ratio 1.00; Singapore 2020--21: T_range 3.0, T_mean 26.6, ratio 1.00; São Paulo 2018--19: T_range 12.9, T_mean 22.9, ratio 0.47; São Paulo 2023--24: T_range 11.9, T_mean 23.8, ratio 0.83; Piura 2017: T_range 4.5, T_mean 23.1, ratio 0.95; Piura 2022--23: T_range 4.1, T_mean 24.8, ratio 0.99; Managua 2019--20: T_range 4.7, T_mean 28.6, ratio 0.82; Managua 2022: T_range 4.3, T_mean 27.1, ratio 0.85; Valle del Cauca 2015--16: T_range 2.2, T_mean 18.5, ratio 1.15; Valle del Cauca 2019--20: T_range 2.1, T_mean 19.2, ratio 0.77; San Luis Potosí 2019--20: T_range 14.2, T_mean 18.0, ratio 0.95; San Luis Potosí 2020--21: T_range 14.4, T_mean 18.0, ratio 0.60

## Per window (window error)

| Window | weeks | peak wk | MS 1/2 | MS 2/3 | MS 5/6 | MS 1 | best net 1/2 | best net 1 | MS clim 1/2 | MS clim 1 | best net clim 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Argentina 2023 | 31 | 13 | 2.59 | 0.90 | 0.65 | 0.60 | 3.88 FNN | 0.38 FNN | 6.02 | 0.44 | 0.38 CNN |
| Argentina 2023--24 | 43 | 31 | 9.08 | 1.71 | 1.87 | 1.24 | 4.32 GRU | 1.11 GRU | 25.70 | 1.10 | 1.10 GRU |
| Honduras 2019--20 | 62 | 25 | 0.33 | 0.23 | 0.16 | 0.12 | 1.51 GRU | 0.09 CNN | 5.53 | 0.08 | 0.09 CNN |
| Honduras 2024 | 48 | 28 | 8.23 | 0.28 | 0.05 | 0.05 | 2.32 GRU | 0.02 GRU | 1.22 | 0.03 | 0.02 GRU |
| Malaysia 2016--17 | 49 | 27 | 0.19 | 0.02 | 0.06 | 0.01 | 0.04 GRU | 0.01 GRU | 0.06 | 0.01 | 0.01 CNN |
| Malaysia 2019--20 | 26 | 13 | 0.77 | 0.01 | 0.01 | 0.01 | 0.11 CNN | 0.01 CNN | 0.44 | 0.00 | 0.01 FNN |
| Laos 2017 | 32 | 20 | 0.69 | 0.19 | 0.02 | 0.02 | 0.22 CNN | 0.02 CNN | 0.06 | 0.02 | 0.02 FNN |
| Laos 2018--19 | 55 | 32 | 8.65 | 0.86 | 0.43 | 0.16 | 4.02 GRU | 0.08 GRU | 3.51 | 0.05 | 0.08 GRU |
| Singapore 2015--16 | 32 | 10 | 2.46 | 0.13 | 0.05 | 0.03 | 0.03 GRU | 0.02 CNN | 2.25 | 0.03 | 0.02 CNN |
| Singapore 2020--21 | 44 | 19 | 0.29 | 0.15 | 0.04 | 0.02 | 0.16 FNN | 0.02 CNN | 0.24 | 0.02 | 0.02 CNN |
| São Paulo 2018--19 | 40 | 24 | 0.49 | 1.15 | 0.08 | 0.05 | 1.83 GRU | 0.03 GRU | 0.37 | 0.02 | 0.03 GRU |
| São Paulo 2023--24 | 61 | 37 | 4.47 | 1.46 | 0.25 | 0.13 | 7.90 GRU | 0.10 GRU | 1.84 | 0.11 | 0.10 GRU |
| Piura 2017 | 28 | 11 | 0.63 | 0.01 | 0.01 | 0.01 | 0.02 Transformer | 0.01 CNN | 2.63 | 0.01 | 0.01 CNN |
| Piura 2022--23 | 57 | 25 | 1.88 | 0.38 | 0.06 | 0.06 | 5.70 GRU | 0.06 GRU | 8.26 | 0.06 | 0.06 GRU |
| Managua 2019--20 | 70 | 30 | 13.78 | 0.15 | 0.19 | 0.19 | 10.81 FNN | 0.11 CNN | 8.27 | 0.15 | 0.11 FNN |
| Managua 2022 | 31 | 26 | 2.40 | 0.24 | 0.03 | 0.03 | 0.23 GRU | 0.03 CNN | 1.37 | 0.02 | 0.03 CNN |
| Valle del Cauca 2015--16 | 57 | 22 | 0.46 | 0.06 | 0.04 | 0.03 | 0.14 GRU | 0.03 CNN | 9.65 | 0.04 | 0.03 CNN |
| Valle del Cauca 2019--20 | 65 | 35 | 10.37 | 0.07 | 0.03 | 0.04 | 3.32 GRU | 0.02 CNN | 7.25 | 0.03 | 0.02 CNN |
| San Luis Potosí 2019--20 | 57 | 34 | 12.83 | 0.66 | 0.20 | 0.14 | 4.76 GRU | 0.10 GRU | 1.41 | 0.14 | 0.10 GRU |
| San Luis Potosí 2020--21 | 45 | 26 | 2.66 | 3.10 | 0.31 | 0.20 | 2.19 FNN | 0.11 GRU | 3.53 | 0.12 | 0.11 GRU |
