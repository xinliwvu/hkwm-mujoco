"""Run the 5-seed 2D Raw-Grid 3-Step Autonomous HKWM benchmark on MuJoCo 4.1.0."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hkwm_mujoco.autonomous_graph import main

if __name__ == "__main__":
    main()
