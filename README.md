# DeepQ-Fab
### Physics-Informed AI for Hardware-Aware Quantum Control

DeepQ-Fab is a research framework that combines **physics-informed neural networks (QPINN)** with **empirical nanofabrication data** to design optimized microwave control pulses for superconducting qubits.

The project demonstrates that AI-generated control waveforms can improve qubit coherence on real hardware.

---

## Key Results

- 162 empirical Josephson junction measurements analyzed
- QPINN architecture with **6,464 parameters**
- **42% reduction in simulated leakage**
- **35.7% improvement in Ramsey $T_2^*$ coherence**
- Experimental validation on **IBM Quantum ibm_fez (Heron r2)**
- **9.64 million shots executed across 964 circuits**
- **Gate fidelity > 99.99%**

---

## Project Structure

```
deepq-fab/
│
├── data/
│   └── raw_nanofab_data/
│
├── src/
│   ├── models/
│   │   └── qpinn_model.py
│   ├── simulation/
│   │   └── derive_qubit_params_advanced.py
│   └── training/
│
├── scripts/
│   ├── generate_figure4a.py
│   ├── generate_figure4b.py
│   ├── generate_figure4d.py
│   ├── fit_ramsey_allruns.py
│   └── fit_hahn_allruns.py
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── hardware_real/
│
├── pulses/
│   ├── qpinn_multi_objective_final.csv
│   ├── drag_optimized.csv
│   └── two_qubit_sqrt_iswap.csv
│
└── manuscript/
    └── deepqfab_manuscript.pdf
```

---

## Hardware Experiments

Experiments were executed on:

```
Backend: ibm_fez
Processor: Heron r2
Qubits: 156
Shots per circuit: 10,000
Total shots: 9.64 million
```

Experiments include:

- T₁ Relaxation
- T₂* Ramsey
- T₂ Hahn Echo
- Randomized Benchmarking

---

## Installation

Clone the repository:

```
git clone https://github.com/raviraja1218/deepq-fab.git
cd deepq-fab
```

Create environment:

```
conda create -n deepqfab python=3.10
conda activate deepqfab
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Running Simulations

Example: generate Ramsey comparison figure

```
python scripts/generate_figure4b_timestamped.py
```

Example: generate RB benchmark figure

```
python scripts/generate_figure4d_rb.py
```

---

## Figures Generated

```
results/figures/

fig4a_updated.png
fig4b_t2star_comparison.png
fig4d_rb.png
```

All figures are exported at **300 DPI** for publication.

---

## Manuscript

The full research manuscript is included in:

```
manuscript/deepqfab_manuscript.pdf
```

Target journal: **Nature Nanotechnology**

---

## Technologies Used

- Python
- PyTorch
- QuTiP
- Qiskit
- IBM Quantum Runtime
- Matplotlib
- NumPy
- SciPy

---

## Citation

If you use this code or data, please cite:

```
R. Raja (2026)
DeepQ-Fab: Physics-Informed AI for Hardware-Aware Quantum Control
```

---

## License

MIT License
