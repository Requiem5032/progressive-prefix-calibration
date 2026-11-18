# Epidemic-window results

Fits: 800; failed (non-finite or > 100x the largest observed value): 0

## Median errors over 20 windows

| Model | Method | 1/2 obs | 1/2 rem | 1/2 win | 2/3 obs | 2/3 rem | 2/3 win | 5/6 obs | 5/6 rem | 5/6 win | 1 obs | 1 rem | 1 win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 0.022 | 3.289 | 1.655 | 0.032 | 0.782 | 0.323 | 0.035 | 0.664 | 0.140 | 0.046 | nan | 0.046 |
| plain | CNN | 0.030 | 3.245 | 1.787 | 0.031 | 0.605 | 0.219 | 0.033 | 0.325 | 0.095 | 0.081 | nan | 0.081 |
| plain | GRU | 0.027 | 2.161 | 1.558 | 0.028 | 0.685 | 0.244 | 0.035 | 0.317 | 0.073 | 0.107 | nan | 0.107 |
| plain | Transformer | 0.033 | 2.398 | 1.393 | 0.034 | 0.758 | 0.264 | 0.040 | 0.338 | 0.128 | 0.075 | nan | 0.075 |
| plain | FNN | 0.030 | 1.848 | 0.944 | 0.031 | 0.652 | 0.228 | 0.036 | 0.381 | 0.129 | 0.104 | nan | 0.104 |
| climate | MS | 0.022 | 6.354 | 3.198 | 0.026 | 2.828 | 0.954 | 0.034 | 1.034 | 0.202 | 0.054 | nan | 0.054 |
| climate | CNN | 0.028 | 1.972 | 1.001 | 0.034 | 0.825 | 0.308 | 0.038 | 0.607 | 0.145 | 0.063 | nan | 0.063 |
| climate | GRU | 0.031 | 2.689 | 1.361 | 0.035 | 0.706 | 0.250 | 0.034 | 0.328 | 0.094 | 0.109 | nan | 0.109 |
| climate | Transformer | 0.030 | 2.323 | 1.180 | 0.032 | 0.774 | 0.276 | 0.042 | 0.423 | 0.147 | 0.077 | nan | 0.077 |
| climate | FNN | 0.029 | 2.463 | 1.258 | 0.031 | 0.882 | 0.356 | 0.034 | 0.528 | 0.132 | 0.078 | nan | 0.078 |

## Window error: mean and max over 20 windows

| Model | Method | 1/2 mean | 1/2 max | 2/3 mean | 2/3 max | 5/6 mean | 5/6 max | 1 mean | 1 max |
|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 2.277 | 8.40 (Laos 2018--19) | 0.466 | 2.71 (San Luis Potosí 2020--21) | 0.272 | 2.06 (Argentina 2023--24) | 0.132 | 1.13 (Argentina 2023--24) |
| plain | CNN | 3.135 | 10.53 (Managua 2019--20) | 0.579 | 3.79 (San Luis Potosí 2020--21) | 0.282 | 2.85 (Argentina 2023--24) | 0.167 | 1.11 (Argentina 2023--24) |
| plain | GRU | 2.739 | 16.84 (Piura 2022--23) | 0.947 | 4.17 (San Luis Potosí 2020--21) | 0.337 | 3.24 (Argentina 2023--24) | 0.217 | 1.12 (Argentina 2023--24) |
| plain | Transformer | 2.245 | 7.47 (Valle del Cauca 2019--20) | 0.651 | 3.74 (San Luis Potosí 2020--21) | 0.297 | 2.87 (Argentina 2023--24) | 0.195 | 1.13 (Argentina 2023--24) |
| plain | FNN | 2.408 | 8.52 (Valle del Cauca 2019--20) | 0.661 | 4.08 (San Luis Potosí 2020--21) | 0.297 | 2.94 (Argentina 2023--24) | 0.263 | 1.11 (Argentina 2023--24) |
| climate | MS | 5.948 | 29.05 (Argentina 2023--24) | 1.994 | 12.91 (São Paulo 2023--24) | 0.419 | 2.40 (Argentina 2023--24) | 0.136 | 1.13 (Argentina 2023--24) |
| climate | CNN | 3.383 | 18.03 (Argentina 2023--24) | 0.698 | 3.89 (San Luis Potosí 2020--21) | 0.307 | 2.81 (Argentina 2023--24) | 0.132 | 1.11 (Argentina 2023--24) |
| climate | GRU | 2.969 | 13.64 (Argentina 2023--24) | 0.948 | 3.92 (San Luis Potosí 2020--21) | 0.296 | 3.15 (Argentina 2023--24) | 0.300 | 1.87 (São Paulo 2018--19) |
| climate | Transformer | 2.416 | 7.49 (Valle del Cauca 2019--20) | 0.632 | 3.86 (San Luis Potosí 2020--21) | 0.291 | 2.60 (Argentina 2023--24) | 0.155 | 1.04 (Argentina 2023--24) |
| climate | FNN | 3.494 | 19.39 (Argentina 2023--24) | 0.732 | 3.88 (San Luis Potosí 2020--21) | 0.296 | 2.80 (Argentina 2023--24) | 0.245 | 1.87 (São Paulo 2018--19) |

## Window error: networks vs the baseline (same model)

Beats the baseline per prefix | best of five per prefix | windows < 0.1 per prefix

- plain MS: beats [0, 0, 0, 0], best [8, 10, 10, 10], <0.1 [2, 5, 8, 12]
- plain CNN: beats [9, 7, 10, 9], best [2, 4, 2, 2], <0.1 [2, 5, 12, 12]
- plain GRU: beats [10, 7, 7, 8], best [5, 2, 4, 5], <0.1 [3, 5, 11, 9]
- plain Transformer: beats [10, 6, 9, 8], best [3, 2, 3, 1], <0.1 [2, 6, 9, 11]
- plain FNN: beats [10, 7, 10, 8], best [2, 2, 1, 2], <0.1 [4, 6, 9, 10]
- climate MS: beats [0, 0, 0, 0], best [6, 5, 9, 9], <0.1 [1, 2, 7, 11]
- climate CNN: beats [13, 13, 10, 11], best [4, 2, 4, 4], <0.1 [3, 6, 8, 14]
- climate GRU: beats [14, 12, 10, 6], best [4, 5, 6, 4], <0.1 [3, 6, 10, 10]
- climate Transformer: beats [14, 15, 9, 9], best [2, 5, 1, 2], <0.1 [3, 5, 9, 12]
- climate FNN: beats [14, 14, 9, 9], best [4, 3, 0, 1], <0.1 [5, 3, 9, 12]

Best of all ten (method x model) per prefix: CNN: [1, 4, 1, 0]; CNN clim: [1, 1, 2, 3]; FNN: [2, 0, 0, 0]; FNN clim: [2, 2, 0, 1]; GRU: [1, 1, 2, 5]; GRU clim: [1, 3, 1, 1]; MS: [7, 4, 6, 3]; MS clim: [4, 4, 4, 6]; Transformer: [0, 1, 3, 0]; Transformer clim: [1, 0, 1, 1]

## Remaining-week error ratio network/baseline, and window ratios

- plain CNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 1.29, 1.36, 0.97
- plain GRU median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 1.06, 1.74, 1.19
- plain Transformer median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.98, 1.41, 1.12
- plain FNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.93, 1.50, 0.96
- climate CNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.49, 0.45, 0.99
- climate GRU median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.56, 0.74, 0.51
- climate Transformer median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.28, 0.33, 1.16
- climate FNN median remaining ratio (network/MS) at 1/2, 2/3, 5/6: 0.56, 0.46, 1.17

## Training

- plain MS: no epoch loop (MATLAB trust-region fits)
- plain CNN: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 67/80; max steps of one epoch's solve 176
- plain GRU: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 78/80; max steps of one epoch's solve 1180
- plain Transformer: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 60/80; max steps of one epoch's solve 256
- plain FNN: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 76/80; max steps of one epoch's solve 452
- climate MS: no epoch loop (MATLAB trust-region fits)
- climate CNN: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 71/80; max steps of one epoch's solve 418
- climate GRU: stopped 0 []; capped epochs 0; best epoch <50: 1/80; best epoch >=900: 77/80; max steps of one epoch's solve 798
- climate Transformer: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 71/80; max steps of one epoch's solve 396
- climate FNN: stopped 0 []; capped epochs 0; best epoch <50: 0/80; best epoch >=900: 69/80; max steps of one epoch's solve 385

## Parameters (whole window)

- climate Lambda_base MS: <1e-3 in 0/20, median 0.41, min 0.02, max 2
- climate Lambda_base CNN: <1e-3 in 10/20, median 0.00105, min 5.8e-06, max 3.1
- climate Lambda_base GRU: <1e-3 in 11/20, median 0.000762, min 7.1e-05, max 5.3
- climate Lambda_base Transformer: <1e-3 in 10/20, median 0.000948, min 1.6e-05, max 0.081
- climate Lambda_base FNN: <1e-3 in 10/20, median 0.000987, min 2.2e-05, max 0.85
- climate c_M MS: <1e-3 in 0/20, median 0.00103, min 0.001, max 0.014
- climate c_M CNN: <1e-3 in 20/20, median 3.38e-05, min 7.4e-07, max 0.00037
- climate c_M GRU: <1e-3 in 20/20, median 6.95e-05, min 5.9e-06, max 0.00031
- climate c_M Transformer: <1e-3 in 19/20, median 5.15e-05, min 2.8e-06, max 0.0025
- climate c_M FNN: <1e-3 in 20/20, median 3.4e-05, min 2.5e-06, max 0.0005

## Average rank over 20 windows (1 = lowest error among the five methods, same model)

| Model | Method | 1/2 obs | 1/2 rem | 1/2 win | 2/3 obs | 2/3 rem | 2/3 win | 5/6 obs | 5/6 rem | 5/6 win | 1 obs | 1 rem | 1 win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | MS | 1.60 | 2.95 | 2.95 | 2.30 | 2.40 | 2.35 | 2.60 | 2.95 | 2.80 | 2.65 | nan | 2.65 |
| plain | CNN | 3.25 | 3.50 | 3.45 | 3.00 | 2.75 | 2.75 | 2.50 | 2.65 | 2.50 | 2.75 | nan | 2.75 |
| plain | GRU | 3.00 | 2.80 | 2.75 | 3.15 | 3.55 | 3.55 | 3.00 | 3.15 | 3.30 | 2.85 | nan | 2.85 |
| plain | Transformer | 3.95 | 2.85 | 2.90 | 3.80 | 3.10 | 3.20 | 4.30 | 3.05 | 3.20 | 3.90 | nan | 3.90 |
| plain | FNN | 3.20 | 2.90 | 2.95 | 2.75 | 3.20 | 3.15 | 2.60 | 3.20 | 3.20 | 2.85 | nan | 2.85 |
| climate | MS | 1.45 | 3.75 | 3.75 | 1.95 | 3.65 | 3.70 | 2.80 | 3.00 | 2.90 | 2.75 | nan | 2.75 |
| climate | CNN | 3.60 | 3.00 | 3.00 | 3.00 | 2.95 | 2.95 | 2.90 | 3.10 | 3.05 | 2.40 | nan | 2.40 |
| climate | GRU | 2.90 | 2.55 | 2.55 | 2.90 | 3.10 | 3.05 | 2.55 | 2.90 | 2.85 | 3.35 | nan | 3.35 |
| climate | Transformer | 3.85 | 2.85 | 2.85 | 3.90 | 2.20 | 2.30 | 3.95 | 3.10 | 3.15 | 3.75 | nan | 3.75 |
| climate | FNN | 3.20 | 2.85 | 2.85 | 3.25 | 3.10 | 3.00 | 2.80 | 2.90 | 3.05 | 2.75 | nan | 2.75 |

## Cost (per window, all four prefixes together)

| Method | Evals plain (M) | Evals climate (M) | Time plain (h) | Time climate (h) | Run plain (h) | Run climate (h) |
|---|---|---|---|---|---|---|
| MS | -- | -- | 0.48 | 1.33 | 9.5 | 26.5 |
| CNN | 0.24 | 0.51 | 0.07 | 0.22 | 0.4 | 1.4 |
| GRU | 1.17 | 0.97 | 0.31 | 0.45 | 2.1 | 2.4 |
| Transformer | 0.30 | 0.41 | 0.09 | 0.19 | 0.5 | 1.0 |
| FNN | 0.46 | 0.53 | 0.12 | 0.24 | 0.7 | 1.3 |

## Climate-forced vs plain (window error)

- MS: 1/2: lower 8, higher 12, median ratio 1.228; 2/3: lower 4, higher 16, median ratio 2.951; 5/6: lower 6, higher 14, median ratio 1.251; 1: lower 8, higher 12, median ratio 1.050
- CNN: 1/2: lower 8, higher 12, median ratio 1.060; 2/3: lower 7, higher 13, median ratio 1.109; 5/6: lower 10, higher 10, median ratio 1.014; 1: lower 8, higher 12, median ratio 1.001
- GRU: 1/2: lower 11, higher 9, median ratio 0.965; 2/3: lower 11, higher 9, median ratio 0.972; 5/6: lower 10, higher 10, median ratio 0.998; 1: lower 4, higher 16, median ratio 1.006
- Transformer: 1/2: lower 7, higher 13, median ratio 1.081; 2/3: lower 14, higher 6, median ratio 0.943; 5/6: lower 11, higher 9, median ratio 0.988; 1: lower 11, higher 9, median ratio 0.999
- FNN: 1/2: lower 11, higher 9, median ratio 0.971; 2/3: lower 10, higher 10, median ratio 1.030; 5/6: lower 9, higher 11, median ratio 1.003; 1: lower 7, higher 13, median ratio 1.003

MS window error per window, plain -> climate, by ratio:

- 1/2: São Paulo 2018--19 1.608->0.129; Managua 2022 0.432->0.067; Laos 2017 1.784->0.422; Malaysia 2019--20 1.372->0.366; Laos 2018--19 8.401->3.162; Valle del Cauca 2019--20 6.003->2.949; Singapore 2020--21 1.396->1.099; Singapore 2015--16 4.038->3.292; San Luis Potosí 2019--20 3.041->3.234; Piura 2017 1.703->2.060; San Luis Potosí 2020--21 2.693->3.356; Argentina 2023 2.857->6.957; Valle del Cauca 2015--16 4.254->12.729; Honduras 2024 0.067->0.307; Honduras 2019--20 1.148->5.780; São Paulo 2023--24 1.783->16.353; Piura 2022--23 1.027->13.043; Managua 2019--20 0.596->12.266; Argentina 2023--24 1.299->29.046; Malaysia 2016--17 0.042->2.344
- 2/3: San Luis Potosí 2020--21 2.712->0.358; Laos 2017 0.142->0.047; Malaysia 2019--20 0.052->0.020; São Paulo 2018--19 0.318->0.137; Singapore 2020--21 0.578->0.632; Argentina 2023 0.329->0.361; Honduras 2019--20 1.006->1.898; Argentina 2023--24 1.419->2.928; San Luis Potosí 2019--20 0.380->0.959; Valle del Cauca 2015--16 0.055->0.153; Piura 2022--23 0.501->1.553; Laos 2018--19 0.237->0.971; Managua 2022 0.335->1.533; Singapore 2015--16 0.093->0.679; Malaysia 2016--17 0.101->0.950; Managua 2019--20 0.488->4.981; Honduras 2024 0.017->0.474; São Paulo 2023--24 0.385->12.910; Valle del Cauca 2019--20 0.166->5.603; Piura 2017 0.015->2.740
- 5/6: São Paulo 2018--19 0.324->0.100; Piura 2022--23 0.305->0.143; Managua 2022 0.025->0.018; San Luis Potosí 2019--20 0.428->0.372; Laos 2018--19 0.129->0.121; Laos 2017 0.024->0.024; Argentina 2023 0.469->0.474; Malaysia 2019--20 0.011->0.012; Argentina 2023--24 2.057->2.397; Honduras 2024 0.018->0.022; Managua 2019--20 0.336->0.436; Singapore 2015--16 0.037->0.055; Singapore 2020--21 0.044->0.068; San Luis Potosí 2020--21 0.157->0.261; São Paulo 2023--24 0.511->0.981; Piura 2017 0.009->0.024; Malaysia 2016--17 0.239->0.766; Honduras 2019--20 0.116->0.635; Valle del Cauca 2015--16 0.039->0.305; Valle del Cauca 2019--20 0.150->1.170
- 1: Argentina 2023 0.265->0.121; Managua 2022 0.024->0.014; Laos 2018--19 0.064->0.044; São Paulo 2018--19 0.041->0.029; Piura 2017 0.009->0.008; Laos 2017 0.022->0.020; Singapore 2015--16 0.028->0.027; Argentina 2023--24 1.131->1.129; Honduras 2019--20 0.101->0.104; San Luis Potosí 2020--21 0.138->0.145; Malaysia 2019--20 0.007->0.007; Piura 2022--23 0.113->0.123; Singapore 2020--21 0.027->0.032; Honduras 2024 0.016->0.019; Malaysia 2016--17 0.010->0.012; San Luis Potosí 2019--20 0.159->0.196; Managua 2019--20 0.164->0.212; São Paulo 2023--24 0.235->0.304; Valle del Cauca 2015--16 0.034->0.063; Valle del Cauca 2019--20 0.052->0.116

MS remaining-week error, climate vs plain:

- 1/2: lower 8, higher 12, median ratio 1.229
- 2/3: lower 4, higher 16, median ratio 4.354
- 5/6: lower 6, higher 14, median ratio 1.309

## Climate benefit vs descriptors (MS, prefix 1/2, window error)

| Descriptor | rho (20 windows) | p | rho (10 locations) | p |
|---|---|---|---|---|
| plain | -0.40 | 0.081 | -0.55 | 0.106 |
| peak_week | +0.29 | 0.209 | -0.20 | 0.588 |
| length | +0.48 | 0.031 | -0.17 | 0.640 |
| T_mean | -0.20 | 0.403 | -0.43 | 0.222 |
| T_range | +0.14 | 0.545 | +0.04 | 0.913 |
| dT27 | +0.29 | 0.204 | +0.48 | 0.169 |
| R_mean | -0.32 | 0.175 | -0.31 | 0.385 |
| R_range | -0.08 | 0.727 | -0.16 | 0.653 |
| corr_T | +0.24 | 0.305 | +0.36 | 0.318 |
| corr_R | -0.19 | 0.417 | -0.28 | 0.426 |

## Climate benefit vs descriptors (MS, prefix 1, window error)

| Descriptor | rho (20 windows) | p | rho (10 locations) | p |
|---|---|---|---|---|
| plain | +0.08 | 0.725 | -0.43 | 0.216 |
| peak_week | +0.47 | 0.040 | +0.19 | 0.606 |
| length | +0.71 | 0.001 | +0.52 | 0.124 |
| T_mean | -0.12 | 0.621 | -0.24 | 0.505 |
| T_range | -0.37 | 0.107 | -0.52 | 0.133 |
| dT27 | +0.20 | 0.404 | +0.20 | 0.579 |
| R_mean | +0.18 | 0.461 | +0.38 | 0.275 |
| R_range | +0.06 | 0.817 | +0.07 | 0.860 |
| corr_T | -0.18 | 0.454 | -0.25 | 0.486 |
| corr_R | -0.21 | 0.379 | +0.08 | 0.838 |

Per-window descriptors (whole window): Argentina 2023: T_range 21.7, T_mean 16.2, ratio 0.46; Argentina 2023--24: T_range 20.7, T_mean 18.1, ratio 1.00; Honduras 2019--20: T_range 6.4, T_mean 22.6, ratio 1.03; Honduras 2024: T_range 9.4, T_mean 22.7, ratio 1.21; Malaysia 2016--17: T_range 2.3, T_mean 24.3, ratio 1.22; Malaysia 2019--20: T_range 1.8, T_mean 24.2, ratio 1.05; Laos 2017: T_range 6.0, T_mean 25.8, ratio 0.92; Laos 2018--19: T_range 12.8, T_mean 25.9, ratio 0.69; Singapore 2015--16: T_range 2.2, T_mean 26.7, ratio 0.97; Singapore 2020--21: T_range 3.0, T_mean 26.6, ratio 1.20; São Paulo 2018--19: T_range 12.9, T_mean 22.9, ratio 0.71; São Paulo 2023--24: T_range 11.9, T_mean 23.8, ratio 1.29; Piura 2017: T_range 4.5, T_mean 23.1, ratio 0.85; Piura 2022--23: T_range 4.1, T_mean 24.8, ratio 1.09; Managua 2019--20: T_range 4.7, T_mean 28.6, ratio 1.29; Managua 2022: T_range 4.3, T_mean 27.1, ratio 0.59; Valle del Cauca 2015--16: T_range 2.2, T_mean 18.5, ratio 1.89; Valle del Cauca 2019--20: T_range 2.1, T_mean 19.2, ratio 2.25; San Luis Potosí 2019--20: T_range 14.2, T_mean 18.0, ratio 1.24; San Luis Potosí 2020--21: T_range 14.4, T_mean 18.0, ratio 1.05

## Per window (window error)

| Window | weeks | peak wk | MS 1/2 | MS 2/3 | MS 5/6 | MS 1 | best net 1/2 | best net 1 | MS clim 1/2 | MS clim 1 | best net clim 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Argentina 2023 | 31 | 13 | 2.86 | 0.33 | 0.47 | 0.26 | 5.23 CNN | 0.29 FNN | 6.96 | 0.12 | 0.33 CNN |
| Argentina 2023--24 | 43 | 31 | 1.30 | 1.42 | 2.06 | 1.13 | 2.11 GRU | 1.11 CNN | 29.05 | 1.13 | 1.04 Transformer |
| Honduras 2019--20 | 62 | 25 | 1.15 | 1.01 | 0.12 | 0.10 | 0.18 Transformer | 0.08 CNN | 5.78 | 0.10 | 0.07 FNN |
| Honduras 2024 | 48 | 28 | 0.07 | 0.02 | 0.02 | 0.02 | 2.25 GRU | 0.02 CNN | 0.31 | 0.02 | 0.02 CNN |
| Malaysia 2016--17 | 49 | 27 | 0.04 | 0.10 | 0.24 | 0.01 | 0.06 GRU | 0.06 GRU | 2.34 | 0.01 | 0.06 FNN |
| Malaysia 2019--20 | 26 | 13 | 1.37 | 0.05 | 0.01 | 0.01 | 0.50 GRU | 0.08 GRU | 0.37 | 0.01 | 0.08 GRU |
| Laos 2017 | 32 | 20 | 1.78 | 0.14 | 0.02 | 0.02 | 0.04 CNN | 0.03 GRU | 0.42 | 0.02 | 0.03 CNN |
| Laos 2018--19 | 55 | 32 | 8.40 | 0.24 | 0.13 | 0.06 | 1.92 Transformer | 0.05 FNN | 3.16 | 0.04 | 0.04 CNN |
| Singapore 2015--16 | 32 | 10 | 4.04 | 0.09 | 0.04 | 0.03 | 0.03 GRU | 0.16 GRU | 3.29 | 0.03 | 0.16 GRU |
| Singapore 2020--21 | 44 | 19 | 1.40 | 0.58 | 0.04 | 0.03 | 0.05 Transformer | 0.41 GRU | 1.10 | 0.03 | 0.02 CNN |
| São Paulo 2018--19 | 40 | 24 | 1.61 | 0.32 | 0.32 | 0.04 | 1.04 CNN | 0.06 FNN | 0.13 | 0.03 | 0.06 CNN |
| São Paulo 2023--24 | 61 | 37 | 1.78 | 0.38 | 0.51 | 0.23 | 3.55 Transformer | 0.10 GRU | 16.35 | 0.30 | 0.10 GRU |
| Piura 2017 | 28 | 11 | 1.70 | 0.01 | 0.01 | 0.01 | 0.01 FNN | 0.01 FNN | 2.06 | 0.01 | 0.01 FNN |
| Piura 2022--23 | 57 | 25 | 1.03 | 0.50 | 0.31 | 0.11 | 6.39 Transformer | 0.11 GRU | 13.04 | 0.12 | 0.14 GRU |
| Managua 2019--20 | 70 | 30 | 0.60 | 0.49 | 0.34 | 0.16 | 0.08 GRU | 0.04 FNN | 12.27 | 0.21 | 0.04 GRU |
| Managua 2022 | 31 | 26 | 0.43 | 0.33 | 0.03 | 0.02 | 0.50 GRU | 0.03 CNN | 0.07 | 0.01 | 0.03 CNN |
| Valle del Cauca 2015--16 | 57 | 22 | 4.25 | 0.05 | 0.04 | 0.03 | 0.15 GRU | 0.03 Transformer | 12.73 | 0.06 | 0.03 CNN |
| Valle del Cauca 2019--20 | 65 | 35 | 6.00 | 0.17 | 0.15 | 0.05 | 5.79 GRU | 0.02 GRU | 2.95 | 0.12 | 0.02 Transformer |
| San Luis Potosí 2019--20 | 57 | 34 | 3.04 | 0.38 | 0.43 | 0.16 | 4.15 GRU | 0.13 GRU | 3.23 | 0.20 | 0.13 GRU |
| San Luis Potosí 2020--21 | 45 | 26 | 2.69 | 2.71 | 0.16 | 0.14 | 1.23 FNN | 0.12 GRU | 3.36 | 0.15 | 0.12 GRU |
