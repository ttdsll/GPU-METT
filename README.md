# METT: GPU-Accelerated Two-Stage Phase II Design

METT searches two-stage, single-arm phase II trial designs based on the Median Event Time Test.
The PyTorch implementation supports local NVIDIA GPU computation and a Streamlit user interface.

## Application features

- Separate interim and final median-survival thresholds (`lambda1` and `lambda2`)
- Exponential, uniform, Weibull, Gamma, and Lognormal survival distributions, with editable
  Weibull/Gamma shape or Lognormal log-scale standard deviation when relevant
- Two user-selected design rules: Target-error matching with tolerances, or
  estimated error upper limits followed by minimum expected sample size under H₀
- One selected design and a ranked list of designs meeting the selected rule
- Local CPU execution and NVIDIA CUDA GPU execution when available
- Design table and CSV export
- Expected sample size, early stopping probability, and duration under both H₀ and H₁

Download the application from GitHub and run it on your computer. When PyTorch detects an NVIDIA
CUDA GPU, **Compute device** in the sidebar defaults to **GPU · CUDA**. You can select **CPU** in
the same menu before starting a search. A computer without CUDA uses its CPU.

## macOS: first-time setup

### Requirements

- macOS 11 or later
- [Miniforge](https://github.com/conda-forge/miniforge) installed
- Internet access during the first setup

The current macOS path is configured for CPU float64 computation. Apple Silicon and Intel Macs are
detected automatically, but Apple MPS acceleration is not enabled. Large searches can therefore
take longer than on a CUDA-capable computer.

### Install

1. On GitHub, select **Code > Download ZIP** and extract the ZIP file.
2. In Finder, open the extracted folder.
3. Double-click `setup_macos.command`.
4. If macOS blocks this download and you trust its source, dismiss the alert and open
   **System Settings > Privacy & Security**. Find `setup_macos.command` in the Security section,
   choose **Open Anyway**, and confirm when prompted.
5. Wait for `Setup completed successfully`, then press Return to close the setup Terminal.

The setup script creates or updates the `mett-app` environment and installs its packages there.
If Miniforge is not found, close and reopen Terminal after installing it.

### Start the application

Double-click:

```text
run_mett_macos.command
```

If macOS blocks the launcher on its first run, follow the same **Privacy & Security > Open Anyway**
steps, this time confirming that the blocked file is `run_mett_macos.command`.

The application opens at <http://localhost:8501>. Keep the Terminal window open while using METT.
Press `Control+C` in that window to stop the application.

## Windows: first-time setup

### Requirements

- Windows 10 or 11
- [Miniforge](https://github.com/conda-forge/miniforge) installed
- Internet access during the first setup
- An NVIDIA GPU and current NVIDIA driver for GPU execution

An NVIDIA GPU is optional. The setup script installs a CPU version when no NVIDIA GPU is detected,
but large searches can take considerably longer.

### Install

1. On GitHub, select **Code > Download ZIP** and extract the ZIP file.
2. Double-click `setup_windows.bat`.
3. Keep the setup window open until it reports that setup completed successfully.
4. Confirm that the installation check reports `CUDA available: True` when an NVIDIA GPU is
   expected.

If Windows does not recognize `conda`, open **Miniforge Prompt**, move to the extracted project
folder, and run:

```bat
setup_windows.bat
```

### Start the application

Double-click:

```text
run_mett_windows.bat
```

The application opens at <http://localhost:8501>. Keep the command window open while using METT.
Press `Ctrl+C` in that window to stop the application.

## Installation check

Setup checks that a candidate table can be converted to Arrow before reporting success. To repeat
this check and see the package versions and compute device, run:

```bash
conda run -n mett-app python python/check_install.py
```

Expected GPU output includes:

```text
CUDA available   : True
GPU              : <GPU name>
[OK] METT can use this computer's NVIDIA GPU.
```

On a Mac, `CUDA available` is expected to be `False`. An Apple Silicon Mac may report
`Apple MPS: True`, but the current validated application path still uses CPU float64 computation.

The current GPU setup installs the PyTorch 2.11.0 CUDA 12.8 build. If installation or CUDA
detection fails, update the NVIDIA driver and consult the current
[PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Application settings

The application uses the following simulation settings.

- Simulation repetitions: 10,000 per hypothesis
- Random seed: 840130
- Numeric precision: float64

Weibull and Gamma shapes default to 2; Lognormal log-scale standard deviation defaults to 0.5.
Only the selected distribution's shape parameter is shown. The same shape or log-scale standard
deviation is used under both hypotheses, and each distribution retains the entered median survival.

The user enters the null and alternative median survival, maximum sample size, accrual rate,
and follow-up duration. After entering the trial parameters, click **Find designs** to view the
selected design and its decision rule. The design selection method and search ranges are under
**Advanced settings**. The selected method determines how α and β inputs are interpreted:

- **Targets (± ε) (`|α̂ − α| < ε₁`, `|β̂ − β| < ε₂`):** For each stage 1 sample size, choose the candidate closest
  to the entered target α and β, retain it only if both estimates fall strictly within their
  entered tolerances, then choose the remaining design with the lowest expected sample size
  under H₀. The target values are not error upper limits.
- **Upper limits (≤) (`α̂ ≤ α`, `β̂ ≤ β`):** The entered α and β are design targets used as upper
  limits for the simulated estimates. Retain all candidates whose estimated α and β are at or
  below those limits, then choose the design with the lowest expected sample size under H₀.
  Target-centered tolerances are not used by this rule.

The app places the selected design beside a table of estimated error rates, power, PET, EN, and
duration under H₀ and H₁, then explains the trial plan in text. After searching, the user can change how
many rows appear in the collapsed design list and CSV without rerunning the search. Up to 30 ranked
designs are retained for display, including the selected design as the first row; the list does not
contain every design evaluated in the search. The selection method is in the CSV filename instead of a
repeated table column. Table and CSV headers use the short symbols explained under **Trial terms**;
λ1, λ2, ED0, and ED1 are in months. If no design qualifies, the app reports that outcome without presenting a
failing candidate as a selected design. The reported operating characteristics are estimated from the search simulation.

## User test

The checklist in [`USER_TEST.md`](USER_TEST.md) covers installation, GPU recognition, launch,
interface clarity, calculation time, and result presentation. When reporting an error, include the
action performed, the full error message, and a screenshot if possible.

## Repository structure

```text
.
├── README.md
├── USER_TEST.md
├── environment-app.yml       # lightweight application environment
├── environment-macos.yml     # macOS-compatible application environment
├── setup_windows.bat         # Windows setup: CPU or NVIDIA GPU
├── run_mett_windows.bat      # Windows application launcher
├── setup_macos.command       # macOS first-time setup
├── run_mett_macos.command    # macOS application launcher
├── .streamlit/
│   ├── config.toml          # Streamlit theme
│   └── style.css            # interface styles
├── python/
│   ├── streamlit_app.py      # Streamlit interface
│   ├── mett2_v2.py           # design search and selection
│   ├── opres_v2.py           # simulation for two thresholds and five distributions
│   ├── km.py                 # batched Kaplan-Meier median
│   └── check_install.py      # local installation and GPU check
└── LICENSE
```

## Current limitations

- A design selected from one finite simulation run may change under another simulation sample.
- The current GPU path uses NVIDIA CUDA. AMD and Apple GPU acceleration are not implemented.
- The current macOS path runs on the CPU, including on Apple Silicon Macs.
- CPU execution is available but can be substantially slower for a large search.

## References

- Park Y. (2021). *Optimal Two-Stage Design of Single arm Phase II Clinical Trials based on Median
  Event Time Test*. PLOS ONE 16(2): e0246448.
- Park Y. and Chen Y. (2023). *Sample Size Determination and Evaluation for Two-stage Adaptive
  Designs of Single-arm Clinical Trials based on Median Event Time Test*. Contemporary Clinical
  Trials Communications.

## License

GPL-2. See [`LICENSE`](LICENSE). The original R package lists Yeonhee Park as an author.
