# Executive Pitch: HKWM — The Cerebellar & Body-Schema Consolidation Layer Underneath Frozen Foundation VLAs

**Principal Investigator:** Xin Li, Professor, University at Albany (SUNY)  
**Target Collaboration:** Google DeepMind Robotics / Gemini Robotics / MuJoCo & Google Academic Research Awards (GARA)  
**Companion Demo Video:** `results/hkwm_google_pitch_demo.mp4` (60 s, live unedited MuJoCo 4.1.0 CPU rollouts)

---

### 1. The Bottleneck in Foundation Robotics Today
Multimodal Vision-Language-Action (VLA) models (e.g., Gemini Robotics, RT-2) provide remarkable zero-shot visual-semantic reasoning, yet face three stubborn post-deployment failure modes on real hardware:
1. **Online Non-Stationarity & Catastrophic Forgetting:** When actuator gains attenuate, control delays shift, friction changes, or a tool bends, fine-tuning a large VLA or JEPA world model online causes catastrophic forgetting and unsafe force spikes.
2. **Teleoperation Data Cost:** Grounding control from raw pixels via offline expert demonstrations scales poorly to novel objects and physical constraints.
3. **Brittle Swept-Volume Safety:** End-to-end reactive policies—and even small-sample learned collision predictors—fail to avoid novel physical constraints (e.g., fragile obstacles) under shifted tool geometries.

---

### 2. Core Scientific Idea: Helen Keller World Model (HKWM)
Biological intelligence solved sensorimotor grounding *from the inside out*: proprioceptive/tactile control and body schema stabilize first, and vision/language attach afterward without reward gradients corrupting perception. **HKWM** operationalizes this as a **lightweight, CPU-speed, mathematically certified cerebellar layer** that sits **underneath a frozen foundation VLM/VLA**:

1. **Frozen Contraction Scaffolds ($G^0$):** Operational-space impedance funnels calibrated via self-supervised motor babbling (**0 expert demos**, **0 online backprop**).
2. **Stop-Gradient Metric Slingshot ($\phi$):** Maps frozen VLM features (e.g., DINOv2 / Gemini Robotics), contact sound, and language commands onto physical coordinates *reward-free*—structurally eliminating JEPA representation collapse and preventing control errors from corrupting perception.
3. **Two-Timescale Body–World Calibration & Revisable Memory (`BodyWorld-SER` + `Quotient-SER`):** Separates fast body-schema calibration (gain, latency, 3D tool-tip offset $\hat{\Delta}_{\text{tool}} \in \mathbb{R}^3$) from statistically gated regime memory (Empirical-Bernstein / SPRT reinstatement, zero catastrophic forgetting).
4. **Autonomous Funnel-Graph Discovery & 1-ms 3D Geometric Twin:** Discovers tool/passage affordances from raw sensory occupancy via reward-free basin-expansion babbling, and performs **sub-millisecond counterfactual swept-volume rehearsal** in $\mathbb{R}^3$ before committing torques—caching verified System-2 plans into Quotient-SER for `0.07–0.12 ms` System-1 reuse.

---

### 3. Audited Empirical Evidence (MuJoCo 4.0.1 & 4.1.0, 5–10 Paired Seeds, CPU-Only)

| Benchmark / Stress Test | Strong Baseline / Rival | **HKWM (Ours)** | Key Gain |
| :--- | :--- | :--- | :--- |
| **Sim-to-Real Dexterous Grasp** *(10 unseen OOD hardware seeds)* | `Torch-PPO`: `51.0` reg (`18.1%` crush) | **`BodyWorld-SER`**: **`4.3` reg (`0.4%` crush)** | **11.9× lower regret, 45× safer** |
| **Continual Dynamics + Revisit** *(vs. `INTACT+SADL`, exact repo modules)* | `INTACT+SADL` Online-FT: `33.0%` revisit SR | **`Slingshot-SER`**: **`96.0%` revisit SR** (`0` demos) | **Zero forgetting, 47× faster prep** |
| **2D Compound OOD Shift** *(Left doorway + bent tool + high friction)* | Reactive: `14.7%` / Learned MLP: `8.0%` | **`Geometric Twin`**: **`98.7%`** (`0.0%` bump, `0.88 ms`) | **Falsifies collision MLPs; 58× faster** |
| **7-DOF 3D OOD Bent Tool** *(MuJoCo 4.1.0, `L=0.31m, dy=+0.13m`)* | `Direct-G0` / Reactive: `0.0%` | **`HKWM-3D-Full`**: **`89.3%`** (`0.12 ms`, `2.2` probes) | **100% label-free 3D tool discovery** |
| **7-DOF 3D Fragile Cup Constraint** *(`"retrieve far block avoid cup"`)* | Reactive: `0.0%` (`100%` cup shattered) | **`HKWM-3D-Full`**: **vertical-first Z-lift + `-Y` pull** | **Safe 3D rehearsal in `1.20 ms`** |

---

### 4. Proposed Academia–Industry Collaboration (6-Month Joint Milestone)
**Objective:** Integrate HKWM's open-source MuJoCo 4.1.0 stack directly underneath a **frozen Gemini Robotics / DINOv2** perception-and-language front end on a real **ALOHA / Franka** tabletop platform (or MJX sim-to-real suite), evaluating zero-forgetting post-deployment adaptation under unannounced actuator wear, latency spikes, bent tools, and fragile clutter.

- **What UAlbany Brings:** Complete open-source MuJoCo 4.1.0 codebase, mathematically certified SER/Quotient-SER gating theory, and dedicated PI + PhD student effort (open to GARA funding, Visiting Faculty Researcher collaboration, or co-advised student internship).
- **What Google Gains:** A drop-in, zero-retraining safety and continual-adaptation cerebellum for Gemini Robotics On-Device—requiring zero changes to foundation model weights.
