# CausalConformal-Edge (ECISS 2027)

Code, data generators, experiment results, figures, and IEEE 6-page A4 LaTeX source for:

**CausalConformal-Edge: Distribution-Shift-Resilient and Safety-Certified Voltage Control for Smart Distribution Grids at the IoT Edge**

Authors: Faezeh Safari (Department of Computer Science, University of Exeter) and Abdolah Chalechale (Department of Computer Engineering, Razi University).

Target venue: 1st International Conference on Electrical, Computer, Intelligent and Sustainable Systems (ECISS 2027), Amirkabir University of Technology (IEEE ID: 73400, ISC: 05260-86735).

Repository: https://github.com/FaezehMillerAI/CausalConformal-Edge

## Project Structure

- `src/grid_sim.py`: Distribution grid simulator wrapping `pandapower` (`case33bw` IEEE 33-bus radial feeder and `mv_oberrhein` 179-bus MV grid), exact nonlinear AC power flow evaluation, finite-difference LinDistFlow sensitivity matrices, and multi-environment causal plus spurious time-series generation.
- `src/models.py`: Lightweight edge-ready PyTorch forecasting models (`CNNBiLSTMForecaster`, `PatchTSTEdge`, and `CausalInvariantEdgeNet`).
- `src/conformal_control.py`: Static split conformal prediction, online Adaptive Conformal Inference (ACI), damped IEEE 1547-2018 Category B Volt-VAR droop, and warm-started LinDistFlow safe QP controller.
- `src/run_experiments.py`: Full 3-seed evaluation across normal and distribution-shift regimes plus ablations, saving JSON/CSV summaries and trajectories.
- `src/plot_figures.py`: Generates all 4 IEEE vector PDF figures in `results/figures/`.
- `paper/main.tex`, `paper/references.bib`, `paper/main.pdf`: Complete 6-page IEEE conference manuscript.

## Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy scipy pandas matplotlib scikit-learn pandapower
.venv/bin/python src/run_experiments.py
.venv/bin/python src/plot_figures.py
tectonic paper/main.tex
```

All experiments run on CPU in a few minutes using fixed random seeds (`42, 43, 44`).
