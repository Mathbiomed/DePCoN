# DePCoN: Deep Predictor–Corrector Networks

Official implementation of

> **Robust Parameter Estimation for Dynamical Systems with Discontinuous Inputs: Deep Predictor-Corrector Networks (DePCoN) Approach**
> Gyeongwan Gu\*, Jinwoo Hyun\*, Hyeontae Jo, Jae Kyoung Kim (\*equal contribution)
> Submitted to *Journal of Computational Physics*.

## Overview

Discontinuous external inputs such as switching rules, pulsed stimuli, or sleep–wake light exposure make the loss landscape of parameter estimation highly irregular. Even for low-dimensional problems, widely used optimizers then become very sensitive to the initial guess.

DePCoN builds smoothing into the optimization itself instead of treating it as a fixed preprocessing step:

1. **Heat-kernel smoothing.** The discontinuous input $S(t)$ is convolved with the heat kernel $K_\tau(t)=\frac{1}{\sqrt{4\pi\tau}}e^{-t^2/(4\tau)}$. This gives a hierarchy of smoothed inputs $\{S_{\tau_n}\}_{n=0}^{N}$ with $\tau_N > \dots > \tau_1 > \tau_0 = 0$, where $S_{\tau_0}=S$ is the original input.
2. **Predictor.** Starting from an initial guess $\vec p_{\tau_N}$ at the coarsest scale, a network $f_\theta$ propagates the estimates toward the original problem, $\vec p_{\tau_{n-1}} = f_\theta(\vec p_{\tau_n})$. In code this is a residual update $\vec p_{\tau_{n-1}} = \vec p_{\tau_n} + (\tau_n-\tau_{n-1})\,g_\theta(\vec p_{\tau_n})$. The network $g_\theta$ is an MLP with layers $d_p \to 64 \to 32 \to 16 \to d_p$ and ReLU activations.
3. **Corrector.** For every scale, the $\tau$-dependent system is solved with a Neural ODE (fixed-step RK4, `torchdiffeq`) and compared with the observations. The scale-wise losses are summed, $L_{\text{multi}} = \sum_{n=0}^{N} L_{\tau_n}$, and $\vec p_{\tau_N}$ and $\theta$ are trained jointly with Adam.
4. **Stopping.** Training stops once the coefficient of variation of $\vec p_{\tau_0}$ over the last logged estimates falls below a threshold.

The estimate reported is $\vec p_{\tau_0}$, the parameter of the original, unsmoothed system.

## Benchmarks

| Key | System | Estimated parameters (code order) | Observations | Input $S(t)$ |
|---|---|---|---|---|
| `CP` | Circadian pacemaker | $G, \gamma, \tau_c, k$ | $y_1, y_2$ at 80 time points on $[0, 144]$ h | Measured wearable light (`data/real_light_data.csv`) |
| `DC` | Non-ideal switched DC buck converter | $r_1, r_2, V_g, v_{fd}$ | $i_L, v_c$ at 100 time points on $[0, 0.1]$ s | Random two-state switching sequence |
| `HR` | Memristive Hindmarsh–Rose neuron | $a, b, A, k_0$ | $x$ only, at 30 time points on $[0, 3]$ s | $\operatorname{sgn}(\sin 4\pi t)$ |

The manuscript writes the circadian parameters as $\vec p=(\tau_c,\gamma,G,k)$. The code stores them in the order $(G,\gamma,\tau_c,k)$.

## Repository structure

```
DePCoN/
├── data/                     # Observations (generated) and the measured light input
│   ├── data_CP.csv
│   ├── data_DC.csv
│   ├── data_HR.csv
│   └── real_light_data.csv
├── results/                  # Outputs of main_*.py
├── source/
│   ├── smoothing.py          # Heat-kernel convolution, differentiable interpolation
│   ├── model.py              # Predictor-corrector network (shared by all systems)
│   ├── utils.py              # Seeding, RK4, observation loading, CV/MAPE, saving
│   ├── runner.py             # Command-line driver used by main_*.py
│   ├── cp.py                 # Circadian pacemaker: model, input, data generation, training
│   ├── dc.py                 # Switched DC converter
│   └── hr.py                 # Memristive Hindmarsh-Rose
├── config.py                 # Paths and hyperparameters for every system
├── data_generation_CP.py     # -> data/data_CP.csv
├── data_generation_DC.py     # -> data/data_DC.csv
├── data_generation_HR.py     # -> data/data_HR.csv
├── main_CP.py                # -> results/CP_DePCoN_seed<k>.csv
├── main_DC.py                # -> results/DC_DePCoN_seed<k>.csv
├── main_HR.py                # -> results/HR_DePCoN_seed<k>.csv
└── requirements.txt
```

## Installation

Python 3.10 or later is required. Everything runs on CPU.

```bash
git clone https://github.com/Mathbiomed/DePCoN.git
cd DePCoN
python -m venv .venv && source .venv/bin/activate   # or: conda create -n depcon python=3.11
pip install -r requirements.txt
```

## Usage

### 1. Generate data (optional)

The observation files are already included in `data/`. To regenerate them, run:

```bash
python data_generation_CP.py
python data_generation_DC.py
python data_generation_HR.py
```

The observations are noise-free samples of the true trajectories. For CP, the light input is measured data, and only the oscillator states are synthetic.

### 2. Run parameter estimation

```bash
python main_CP.py                 # one trial, seed 0
python main_DC.py
python main_HR.py
```

Each seed draws its own initial guess uniformly from $P_o=[\vec p_o/4,\,4\vec p_o]$. To repeat the 30 randomized trials reported in the paper, run:

```bash
python main_CP.py --seeds $(seq 0 29)
```

For a quick check, use `--max-epochs` to cap training (for example, `--max-epochs 50`).

### 3. Outputs

Each trial writes `results/<SYSTEM>_DePCoN_seed<k>.csv` with these columns:

| Column | Meaning |
|---|---|
| `seed`, `epoch`, `time` | Random seed, number of epochs, training time in seconds (excludes data loading and smoothing) |
| `stop_reason` | `CV threshold`, `max_epochs`, or `NaN loss` |
| `init_<p>`, `est_<p>` | Initial guess $\vec p_{\tau_N}$ and final estimate $\vec p_{\tau_0}$ |
| `MAPE` | $\frac{1}{d_p}\sum_i \lvert \hat p_i - p_{o,i}\rvert / \lvert p_{o,i}\rvert$, as a fraction |

With more than one seed, `results/<SYSTEM>_DePCoN_summary.csv` collects all trials, and the mean ± standard deviation of the MAPE is printed.

## Configuration

All hyperparameters are set in `config.py` (`CP_CONFIG`, `DC_CONFIG`, `HR_CONFIG`). The defaults are the settings used in the paper (Supplementary Table S1).

| Setting | CP | DC | HR |
|---|---|---|---|
| Positive smoothing scales $\tau_N,\dots,\tau_1$ | $10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}$ | $10^{-2.5}, 10^{-5}, 10^{-7.5}, 10^{-10}$ | $1, 10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}$ |
| Kernel half-width (grid points) | 1000 | $\lceil 3.5\sqrt{2\tau}/\Delta t\rceil$ | $\lceil 3.5\sqrt{2\tau}/\Delta t\rceil$ |
| RK4 steps per observation interval | 36 | 20 | 20 |
| Adam learning rate | $10^{-3}$ | $10^{-3}$ | $5\times10^{-4}$ |
| Trajectory loss | MSE | L1 | L1 |
| Predictor output | $\lvert \cdot \rvert$ of residual update | $\lvert \cdot \rvert$ of residual update | residual update |
| CV threshold | $10^{-3}$ | $5\times10^{-3}$ | $5\times10^{-2}$ |
| CV checked when | epoch > 100 | finest-scale loss < 0.05 | finest-scale loss < 0.005 |
| Max epochs / log interval | 50,000 / 10 | 50,000 / 10 | 50,000 / 10 |

The CV is computed over the last 10 logged estimates of $\vec p_{\tau_0}$.

Some details are specific to each system:

- **HR.** Only $x$ is observed. At every epoch, the unobserved states $(y,\phi)$ at the start of each observation interval are reconstructed by integrating the model with the current estimate (RK4, 1,000 grid points) and are then detached. The bipolar input is smoothed as $K_\tau * (S-1) + 1$.
- **CP.** The light input is set to zero during sleep, clipped at 5,000 lux, and transformed as $(250\,I/I_0)^{0.6}$.

## Citation

The paper is under review. Until it is published, please cite:

```bibtex
@article{gu2026depcon,
  title   = {Robust Parameter Estimation for Dynamical Systems with Discontinuous Inputs:
             Deep Predictor-Corrector Networks (DePCoN) Approach},
  author  = {Gu, Gyeongwan and Hyun, Jinwoo and Jo, Hyeontae and Kim, Jae Kyoung},
  journal = {Submitted to Journal of Computational Physics},
  year    = {2026}
}
```

## License

TBD
