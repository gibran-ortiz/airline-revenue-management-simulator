# Stochastic Revenue Management & Capacity Allocation Simulator

An interactive Python simulation tool built to model capacity allocation, dynamic pricing trade-offs, and yield optimization under stochastic demand.

## Overview
This simulator models the classic **spoilage vs. spill** trade-off in revenue management. It evaluates expected marginal revenue across variable demand distributions using the **Critical Ratio** ($CR = \frac{C_u}{C_u + C_o}$) to calculate optimal inventory protection levels.

## Key Operational Concepts
- **Littlewood's Rule / EMSR:** Balances discount demand against the probability of selling high-yield inventory.
- **Stochastic Demand Modeling:** Simulates distribution curves to capture demand variance.
- **Sensitivity Analysis:** Real-time parameter tuning for show-rates, cancellation penalties, and capacity constraints.

## Tech Stack
- **Language:** Python
- **Libraries:** NumPy, Matplotlib

## Setup & Running Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR-USERNAME/revenue-management-simulator.git](https://github.com/YOUR-USERNAME/revenue-management-simulator.git)
   cd revenue-management-simulator

## Install Dependencies   
1. Bash
    py -m pip install -r requirements.txt

## Run the application
2. Bash
   py "Revenue Management Sim.py"