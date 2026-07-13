# Physics-Informed GRU Network with Curriculum Learning for Li-ion Cell Temperature Prediction

This repository implements a high-accuracy, lightweight, and thermodynamically consistent **Physics-Informed Gated Recurrent Unit (PINN-GRU)** network to predict cylindrical lithium-ion cell surface temperatures in real time. It was developed as the course project for **ID5030** (Group 17) at **IIT Madras**.

---

## 📌 Problem Statement

Predicting cell surface temperature $T(t)$ in real time is highly safety-critical in Battery Management Systems (BMS) to prevent thermal runaway ($>60^\circ\text{C}$) or lithium plating ($<0^\circ\text{C}$). However:
1. **Thermal Inertia & Actuation Latency**: Core heat spikes manifest at the surface with lag, making reactive thermal management inadequate. 
2. **Computational Constraints**: Embedded BMS microcontrollers require models with small memory footprints ($\leq 500\text{ KB}$) and low processing overhead ($\leq 500\text{ ops/s}$).
3. **Data Efficiency**: Models must train using small datasets (collected from $\leq 5$ cells).
4. **Safety Objective**: The model must never dangerously underestimate temperature; under-predictions must be heavily penalized.

### Stated Objectives
- **Obtain State-of-Charge (SoC)** using Coulomb counting over drive profiles.
- **Identify physical parameters** ($R(\text{SoC}, T)$ and $\partial U/\partial T(\text{SoC})$ lookup tables) from Hybrid Pulse Power Characterization (HPPC) and constant-current tests.
- **Design a PINN-GRU architecture** predicting $dT/dt$ rather than absolute temperature, utilizing a first-order Euler rollout:
  $$T_{k+1} = T_k + \left(\frac{dT}{dt}\right)_k \cdot \Delta t$$
- **Implement a stabilization curriculum** growing rollout windows from 8 to 64 steps to avoid backpropagation gradients exploding.
- **Benchmark performance** targeting MAE $\leq 1.0^\circ\text{C}$ on unseen cells.

---

## 💡 Solution Overview

Rather than treating battery parameters as learnable weights (which leads to optimization ambiguity), this project **identifies physical parameter surfaces experimentally and fixes them as trusted lookup tables**. The GRU network then only learns the high-frequency correction (error residual) to the physical model.

### 🧪 Governing Physics: Lumped-Capacity Thermal Model
$$\frac{dT}{dt} = \frac{1}{m \cdot c_p} \left[ I^2 \cdot R(\text{SoC}, T) + I \cdot T \cdot \frac{\partial U}{\partial T}(\text{SoC}) - h_{\text{eff}} \cdot (T - T_{\text{amb}}) \right]$$

- **Joule Heating** ($I^2 R$): Heat generated from internal impedance.
- **Entropic Heat** ($I \cdot T \frac{\partial U}{\partial T}$): Reversible heat from electrochemical reactions.
- **Convective Cooling** ($h_{\text{eff}}(T - T_{\text{amb}})$): Heat loss to the environment.
- **Thermal Inertia** ($m \cdot c_p$): Defined using Molicel P45B parameters ($m = 0.070\text{ kg}$, $c_p = 900\text{ J/kg}\cdot\text{K}$).

### 🛠️ Key Training Innovations

1. **Asymmetric Data Loss**: Penalizes under-prediction 5× more severely than over-prediction, forcing predictions to fail safely:
   $$\mathcal{L}_{\text{data}} = \frac{1}{N} \sum_{i=1}^N w_i (T_{\text{pred}} - T_{\text{data}})^2 \quad \text{where } w_i = \begin{cases} 1.0 & \text{if } T_{\text{pred}} \geq T_{\text{data}} \\ 5.0 & \text{if } T_{\text{pred}} < T_{\text{data}} \end{cases}$$
2. **Curriculum Learning**: Progressively grows the Backpropagation Through Time (BPTT) rollout window ($W \in \{8, 16, 32, 48, 64\}$) as validation loss stabilizes, curbing gradient explosions.
3. **Adaptive Physics Weight & Transition Freeze**: Automatically balances data loss against physical ODE residuals, freezing parameter adjustments for 15 epochs after each curriculum window expansion.
4. **Learnable Initial Hidden State ($h_0$)**: Solves the standard "cold-start bias" in recurrent models by optimizing the steady-state thermal momentum directly.

---

## 📈 Results Summary

On a held-out unseen test cell, our final stabilized **PINN-GRU** model outperforms other configurations:

| Model | MAE ($^\circ\text{C}$) | $R^2$ Score | Rollout Stability | Footprint |
| :--- | :---: | :---: | :---: | :---: |
| **Lookup-Table Baseline** | $\leq 1.20$ (max) | — | Yes | Large |
| **Model 1 (Pure MLP, No Physics)** | 0.425 | 0.320 | No | — |
| **Model 2 (MLP with rolling features)** | 0.013 | $>0.990$ | No (Diverges on Rollout) | — |
| **Model 3 (Pure LSTM)** | High Drift | — | No (Drifts over time) | — |
| **PINN-GRU (Ours)** | **0.242** | **0.998** | **Yes (Robust)** | **$\approx 8\text{ KB}$ ($\approx 9000$ params)** |

- **BMS Deployment Ready**: Occupies $\approx 8\text{ KB}$ of storage (100× smaller than Dual-LUT baselines).
- **Execution Efficiency**: Requires only 192 Multiply-Accumulate Operations (MACs) per step, achieving 3,355 inferences/second on low-cost BMS microcontrollers.

---

## 📁 Repository Structure

```bash
├── data/                                 # Relocated dataset and lookup tables
│   ├── charge30c1c.csv                   # Charging profiles at 30°C
│   ├── charge40c1c.csv                   # Charging profiles at 40°C
│   ├── charge50c1c.csv                   # Charging profiles at 50°C
│   ├── discharge30c1c.csv                # Discharging profiles (1C, 2C, 3C)
│   ├── discharge30c2c.csv
│   ├── discharge30c3c.csv
│   ├── discharge40c2c.csv
│   ├── discharge40c3c.csv
│   ├── discharge50c1c.csv
│   ├── discharge50c3c.csv
│   ├── dudt_table.csv                    # Entropic Coefficient lookup table
│   └── Rtable.csv                        # Internal Resistance lookup table
├── Final Submission/                     # Submitted project deliverables
│   ├── Group17_Project_Report.pdf        # ASME-formatted final research paper
│   ├── Group17_Source_Code.ipynb         # Duplicate copy of source code
│   ├── Group17_Source_Code_with_Output_Results.pdf
│   ├── Group17_PPT_Video.mp4             # 5-minute video presentation
│   └── Group17.zip                       # Zipped submission archive
├── annsoln.ipynb                         # Code File 1: Pure ANN model baseline
├── pinncodewithnocurrenttemp.ipynb        # Code File 2: Basic PINN (without recurrence)
└── pinn_gru_curriculum.ipynb             # Code File 3: Final PINN-GRU with Curriculum & Ensembling
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ and PyTorch installed. You can install all dependencies via:
```bash
pip install numpy pandas matplotlib torch scikit-learn
```

### 2. Running the Models
The notebooks are pre-configured to look for source files in the `data/` folder:
- **Run the ANN Baseline**: Open and run all cells in [annsoln.ipynb](file:///home/chandran/Desktop/PINNcelltempPrediction/annsoln.ipynb) to train the pure data-driven model.
- **Run the Basic PINN**: Open and run all cells in [pinncodewithnocurrenttemp.ipynb](file:///home/chandran/Desktop/PINNcelltempPrediction/pinncodewithnocurrenttemp.ipynb) to inspect the basic Physics-Informed model.
- **Run the Curriculum & Ensemble Model**: Open and run all cells in [pinn_gru_curriculum.ipynb](file:///home/chandran/Desktop/PINNcelltempPrediction/pinn_gru_curriculum.ipynb) to train the final hybrid PINN-GRU network with sequence growth.

Each notebook automatically outputs training metrics, saves trained checkpoint parameters, and visualizes validation graphs inside a local `outputs/` directory.
