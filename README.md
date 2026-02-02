# MCM2026-Team2602412
The appendix
1. **Electrochemical Layer:** Models Voltage ($V_{term}$) and State-of-Charge (SOC)
2. **Thermal Layer:** Simulates device temperature evolution based on Joule heating
3. **Power Consumption Layer:** Calculates real-time load based on user usage scenarios

This code serves as the computational core for our paper, providing simulation capabilities.

## Project Structure

* `MCM2026-Team-2602412-Appendix.py`: The main executable script containing the model
* `README.md`: This documentation file.
* `discharge_curves.png`: (Output) Visualization of Voltage and Temperature over time
* `sensitivity_tornado.png`: (Output) Visualization of parameter sensitivity.

## Quick Start

## Prerequisites

The model is written in **Python 3.10** and requires only standard scientific libraries.

**Required Libraries:**
* `numpy`
* `matplotlib`

### Installation

1. **Clone the repository:**
git clone [https://github.com/Reve-2602412/MCM2026-Team2602412.git](https://github.com/Reve-2602412/MCM2026-Team2602412.git)
cd MCM2026-Team2602412

2. **Install dependencies:**
pip install numpy matplotlib

### Usage

Run the main script directly to reproduce the results found in the paper:

python MCM2026-Team-2602412-Appendix.py
