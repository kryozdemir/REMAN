# M22 scenario illustrations
Two new publication figures: F16 (synthetic challenge) and F17 (Gazebo/PX4). They show prescribed pedestrian input motion, not controller trajectories or outcomes. Examples selected deterministically as first scenario per archived category, independent of outcome. No simulator was rerun. The direct dashed line is the start--goal segment; it is not an actual trajectory. F16 uses frames 5--25 inclusive (navigation-relative 0--10 seconds). F17 uses the frozen trajectory integrator sampled every 0.5 s from 0--8 s.
 
Source files copied from the original synthetic results archive and frozen Gazebo/PX4 repo snapshot. Extraction verifies both synthetic data SHA-256 hashes and the flight manifest/code hashes against recorded values; the reconstructed full flight manifest equals the archived manifest. For the figure generation only, run:

    python generate.py

To reproduce the plot input CSVs from scratch (NumPy required; the binary pickle is restricted to whitelisted NumPy classes and checked against a frozen hash):
 
    python extract_scenarios.py ../../local_inputs/synthetic_challenge/challenge.cpkl source/challenge.json source/E14c_scenarios.json source/flight_scenarios.py
    python generate.py

Requires NumPy, pandas, Matplotlib, Pillow. PNG/TIFF are 600 DPI; PDF/SVG vector. The archived synthetic_driver.py is retained for provenance, not run by these commands. Full M21 figure package remains applicable for F01--F15.
