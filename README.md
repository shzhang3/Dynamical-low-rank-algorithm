# Low-Rank Solver for the Boltzmann Equation

This project is a Python implementation of a low-rank solver for the 2D Boltzmann equation, based on the methods described in the paper: ["A fast spectral method for the Boltzmann collision operator for all ranges of interactions"](https://www.sciencedirect.com/science/article/pii/S002199912500395X) and similar low-rank approximation techniques.


## Project Goal

The primary goal was to convert a functional but monolithic research script into a clean, maintainable, and user-friendly Python package suitable for a software engineering portfolio. This showcases the ability to:
- Understand and work with complex scientific algorithms.
- Structure code logically using modules and clear separation of concerns.
- Write readable, documented, and reusable code.
- Create a simple command-line interface (CLI) for running simulations.
- Manage project dependencies effectively.

## Project Structure

```
dlr-boltzmann-solver/
├── src/
│   ├── collision.py          # The Boltzmann collision operator
│   ├── initial_conditions.py # Functions to set up problem scenarios
│   ├── numerics.py           # Core numerical schemes (e.g., MUSCL)
│   ├── solvers.py            # Main solver functions (Full and DLR)
│   └── visualization.py      # Plotting and results visualization
│
├── main.py                     # Main script with CLI to run simulations
├── requirements.txt            # Project dependencies
└── README.md                   # This file
```

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd dlr-boltzmann-solver
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run a Simulation

You can run the simulation from the command line using `main.py`. The script uses `argparse` to accept different parameters.

**Example 1: Run both the Full and DLR solvers for the 'sin' problem.**

```bash
python main.py
```

**Example 2: Run only the DLR solver with a rank of 8 and a max time of 0.2.**

```bash
python main.py --methods dlr-xl --rank 8 --tmax 0.2
```

**Example 3: Run the 'shock' problem.**

```bash
python main.py --problem shock
```

The output plots (`rho_comparison.png`, `u_comparison.png`, `T_comparison.png`) will be saved in the `simulation_results/` directory.

### Sample Output

Here is a sample plot showing the comparison of density (ρ) between the full solver and the DLR approximation.

*(You would insert one of your generated images here, e.g., `simulation_results/rho_comparison.png`)*

![Density Comparison](simulation_results/rho_comparison.png)