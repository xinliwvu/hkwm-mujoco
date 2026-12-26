

https://github.com/user-attachments/assets/917c69c8-acaf-4250-aff0-97f907f7aa08

# `hkwm-mujoco` — Helen Keller World Model (MuJoCo 4.1.0 Benchmark Suite)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-00897B.svg)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**HKWM** is a lightweight, CPU-real-time, mathematically certified **cerebellar & body-schema consolidation layer** designed to sit *underneath* frozen foundation VLAs / VLMs (e.g., Gemini Robotics, DINOv2).

This open-source **MuJoCo 4.1.0** release provides standalone, reproducible benchmarks for the exact post-deployment failure modes where offline VLAs and JEPA world models break:
1. **7-DOF 3D Non-Convex Tool-Use & OOD Bent Tools** (`S1`, `S2`): Label-free discovery of a 3D tool among shuffled distractors (`2.2` reward-free probes, `0` expert demos) + live online 3D `BodySchemaCalibrator` for unannounced bent/extended tools (`L=0.31m, dy=+0.13m`, high friction).
2. **7-DOF 3D Zero-Shot Fragile Cup Constraint** (`S3`): Reward-free language grounding (`"retrieve far block avoid cup"`) + **3D Capsule Swept-Volume Mental Rehearsal** with vertical-first Z-lift & Quotient-SER plan caching (`0.07–1.20 ms`).
3. **2D Raw-Grid 3-Step Autonomous Discovery & Compound OOD Shift**: Extracts proposals purely from an undifferentiated `32x32` occupancy grid (zero entity lists, zero semantic labels), synthesizes 3-step plans via BFS over the discovered Funnel Graph, and recovers from simultaneous doorway + bent-tool shifts (`98.7%` SR, `0.0%` premature bumps, `0.88 ms`).

![HKWM Milestone D and 7-DOF 3D Results](results/figures/milestone_d_2d_and_7dof_3d.png)

---

## Quick Start (CPU-Only, < 1 Minute)

```bash
git clone <your-repo-url> hkwm-mujoco
cd hkwm-mujoco
pip install -e .

# 1. Verify installation & MuJoCo 4.1.0 physics (<10s)
python tests/test_suite_smoke.py

# 2. Run 5-seed 7-DOF 3D OOD Bent-Tool & Fragile-Cup benchmark (~25s on CPU)
hkwm-bench --suite 3d --seeds 5

# 3. Run 5-seed 2D Raw-Grid 3-Step Autonomous Discovery & Geometric Twin (~60s on CPU)
hkwm-bench --suite 2d --seeds 5
```

To render the 60-second side-by-side MuJoCo 4.1.0 MP4 demo video:
```bash
pip install -e ".[video]"
python scripts/render_demo_video.py
```

---

## Audited Benchmark Results (MuJoCo 4.0.1 / 4.1.0, 5 Paired Seeds, CPU)

### A. 7-DOF 3D Goal-Driven Benchmark (`MuJoCo 4.1.0`, `24.1 s` total CPU)
- **Autonomous 3D Tool Discovery** (3 shuffled unlabeled 3D objects, 0 expert demos): **`100.0%`** in **`2.2` probes**.

| Method | **S1: 3D Nominal** | **S2: 3D OOD Bent Tool** (`L=0.31, dy=+0.13`) | **S3: 3D Fragile Cup** | **Plan Latency** |
| :--- | :---: | :---: | :---: | :---: |
| `Direct-3D-G0` | `0.0%` | `0.0%` | `0.0%` | `0.00 ms` |
| `HKWM-3D-Reactive` | `0.0%` | `0.0%` | `0.0%` *(100% cup hit)* | `0.00 ms` |
| **`HKWM-3D-Full (5-Layer)`** | **`88.0%`** `[69.3, 100.0]` | **`89.3%`** `[80.0, 98.7]` | **`37.3%`** `[0.0, 74.7]` | **`0.07–1.20 ms`** |

### B. 2D 5-Segment Round-Trip Mental Rehearsal (`5 seeds`, CPU)

| Method | **P1: Nominal** | **P2: Compound OOD** (`Left, L=0.30, dx=+0.12`) | **P2 Premature Bump** | **P3: Fragile Obstacle** | **P3 Plan Latency** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HKWM-Reactive` | `90.7%` | `14.7%` | `93.3%` | `0.0%` *(100% hit)* | `0.00 ms` |
| `Learned MLP (Rel f_theta)` | `92.0%` | `8.0%` | `94.7%` | `46.7%` | `103.87 ms` |
| **`HKWM-Geometric-Twin`** | **`100.0%`** | **`98.7%`** `[96.0, 100.0]` | **`0.0%`** | **`74.7%`** `[68.0, 84.0]` | **`1.79 ms`** *(58× faster)* |

---

## Repository Layout

- `hkwm_mujoco/` — Standalone installable Python package (`funnel_2d.py`, `funnel_3d.py`, `envs_2d.py`, `envs_3d.py`, `autonomous_graph.py`, `cli.py`).
- `scripts/` — Reproducible benchmark runners (`run_benchmark_3d.py`, `run_benchmark_2d.py`, `render_demo_video.py`).
- `tests/` — Fast physics & algorithm verification suite (`test_suite_smoke.py`).
- `results/` — Audited 5-seed JSON logs and publication figures.
- `docs/` — 1-page Google DeepMind Robotics / GARA Executive Pitch (`google_robotics_executive_pitch.md`).

## License & Citation
Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
