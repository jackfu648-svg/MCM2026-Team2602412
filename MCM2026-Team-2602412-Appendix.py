"""
MCM 2026 Problem A - Team 2602412
Physics-Based Continuous-Time Model for Battery Prediction
Includes:
  1. Coupled Electrochemical-Thermal Model (Section 3)
  2. Model Validation Framework (Section 4)
  3. Global Sensitivity Analysis (Section 5)
"""

import numpy as np
import matplotlib.pyplot as plt

# from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==========================================
# PART 1: PHYSICS-BASED DIGITAL TWIN CLASS
# ==========================================

class BatteryDigitalTwin:
    """
    Implements the Three-Layer Coupled Architecture described in Section 3.1
    """
    def __init__(self, params=None):
        # Default physical parameters calibrated from CALCE Dataset (Section 3.2)
        self.params = {
            'Q_pack_mAh': 4000.0,       # Nominal Capacity (Assumption 1)
            'R_ref': 0.0429,            # Reference Internal Resistance [Ohm] (Section 3.2.3)
            'E_a': 25000.0,             # Activation Energy [J/mol]
            'R_gas': 8.314,             # Ideal Gas Constant
            'T_ref': 298.15,            # Reference Temp (25 C in K)
            'm_eff_cp': 800.0,          # Effective Thermal Mass [J/K] (Section 3.3.1)
            'A_eff': 0.025,             # Effective Surface Area [m^2]
            'h_eff': 5.0,               # Convective Heat Transfer Coeff [W/m^2K] (Table 1)
            'T_amb': 298.15,            # Ambient Temperature [K]
            'cutoff_voltage': 3.0,      # UVLO Threshold [V]
            'initial_soc': 1.0          # 100% Charge
        }
        if params:
            self.params.update(params)

    def get_ocv(self, soc):
        """
        Open-Circuit Voltage (OCV) Curve.
        Approximates the 6th-order polynomial for LCO chemistry (Eq 2).
        """
        # Simplified LCO curve approximation for demonstration
        return 3.0 + 1.2 * soc - 0.6 * (soc**2) + 0.3 * (soc**3) + 0.1 * np.exp(soc-1)

    def get_internal_resistance(self, soc, temp_k):
        """
        Coupled Internal Resistance Model (Section 3.2.3, Eq 3 & 4).
        Captures the 'Voltage Cliff' at low SoC and Arrhenius thermal sensitivity.
        """
        p = self.params
        
        # 1. SoC Dependence: U-shaped penalty function (Eq 4)
        k_low = 10.0
        f_soc = 1.0 + k_low * (0.2 - soc)**2 if soc < 0.2 else 1.0
        
        # 2. Temperature Dependence: Arrhenius Kinetics (Eq 3)
        arrhenius_term = np.exp((p['E_a'] / p['R_gas']) * (1/temp_k - 1/p['T_ref']))
        
        return p['R_ref'] * f_soc * arrhenius_term

    def simulate_discharge(self, power_load_watts, time_step_s=1.0):
        """
        Main Solver Loop (Section 3.6).
        Solves the system of Differential-Algebraic Equations (DAEs).
        """
        # Initialize State
        soc = self.params['initial_soc']
        temp_k = self.params['T_amb']
        current_capacity_Ah = self.params['Q_pack_mAh'] / 1000.0
        
        time_seconds = 0
        history = {'time_h': [], 'soc': [], 'voltage': [], 'temp_c': [], 'current': []}
        
        # Simulation Loop
        while soc > 0.05: # Stop at 5% SoC (Section 3.6.1)
            
            # --- Step A: Electrical Solution (Layer 1) ---
            voc = self.get_ocv(soc)
            r_int = self.get_internal_resistance(soc, temp_k)
            
            # Solve Quadratic Constraint: P = V_term * I => R*I^2 - Voc*I + P = 0
            delta = voc**2 - 4 * r_int * power_load_watts
            
            if delta < 0:
                print(f"  [Warning] Voltage Collapse at SoC {soc:.2f}! Load {power_load_watts}W too high.")
                break # Battery dead (cannot sustain power)
                
            i_load = (voc - np.sqrt(delta)) / (2 * r_int) # Discharge Current
            v_term = voc - i_load * r_int
            
            if v_term < self.params['cutoff_voltage']:
                break # UVLO Triggered

            # --- Step B: Thermal Solution (Layer 2) ---
            # Heat Generation (Joule Heating)
            q_gen = (i_load**2) * r_int 
            # Heat Dissipation (Newton's Law of Cooling)
            q_loss = self.params['h_eff'] * self.params['A_eff'] * (temp_k - self.params['T_amb'])
            
            # Update Temperature (Euler method)
            d_temp = (q_gen - q_loss) / self.params['m_eff_cp']
            temp_k += d_temp * time_step_s
            
            # --- Step C: State Update ---
            d_soc = -i_load / (3600.0 * current_capacity_Ah)
            soc += d_soc * time_step_s
            time_seconds += time_step_s
            
            # --- Logging (Downsample for memory) ---
            if time_seconds % 60 == 0: 
                history['time_h'].append(time_seconds/3600.0)
                history['soc'].append(soc)
                history['voltage'].append(v_term)
                history['temp_c'].append(temp_k - 273.15)
                history['current'].append(i_load)
                
        tte_hours = time_seconds / 3600.0
        return history, tte_hours

# ==========================================
# PART 2: VALIDATION MODULE (No Sklearn Version)
# ==========================================

def validate_model():
    """
    Corresponds to Section 4.3 and Table 3 in the paper.
    Compares model predictions against 'Ground Truth' benchmarks.
    """
    print("\n" + "="*50)
    print(" >>> PART 2: Model Validation (Section 4.3)")
    print("="*50)
    
    # Scenarios from Table 3 in PDF
    scenarios = {
        'S1 (Light Idle)': 0.38,
        'S5 (Moderate Social)': 1.85,
        'S9 (Heavy Gaming)': 5.85
    }
    
    # Ground Truth TTE from Table 3 (Measured/Simulated Truth)
    ground_truth = np.array([41.2, 8.2, 2.2]) 
    predictions = []
    
    model = BatteryDigitalTwin()
    
    print(f"{'Scenario':<25} | {'Power (W)':<10} | {'Pred TTE (h)':<12}")
    print("-" * 55)
    
    for name, power in scenarios.items():
        _, tte = model.simulate_discharge(power)
        predictions.append(tte)
        print(f"{name:<25} | {power:<10.2f} | {tte:<12.2f}")
    
    predictions = np.array(predictions)
    
    # --- Manual Error Calculation (Replaces sklearn) ---
    # RMSE: Root Mean Squared Error
    mse = np.mean((ground_truth - predictions) ** 2)
    rmse = np.sqrt(mse)
    
    # MAPE: Mean Absolute Percentage Error
    mape = np.mean(np.abs((ground_truth - predictions) / ground_truth)) * 100
    
    print("-" * 55)
    print(f"Validation Metrics:")
    print(f"  RMSE: {rmse:.4f} hours")
    print(f"  MAPE: {mape:.2f}% (Goal < 5% per Section 4.6)")
    print("="*50)

# ==========================================
# PART 3: SENSITIVITY ANALYSIS
# ==========================================

def sensitivity_analysis_full():
    """
    Corresponds to Section 5.0 in the paper.
    Performs OAT (One-at-a-Time) perturbation to generate a Tornado Plot.
    """
    print("\n" + "="*50)
    print(" >>> PART 3: Sensitivity Analysis (Section 5.0)")
    print("="*50)
    
    base_load = 2.0 # W (Average load)
    model = BatteryDigitalTwin()
    _, base_tte = model.simulate_discharge(base_load)
    print(f"Baseline TTE ({base_load}W): {base_tte:.2f} hours\n")
    
    # Parameters to test (From Table 6)
    params_to_test = [
        ('h_eff', 'Cooling (h_eff)'),
        ('T_amb', 'Ambient Temp'),
        ('R_ref', 'Internal Resistance'),
        ('Q_pack_mAh', 'Battery Capacity')
    ]
    
    perturbation = 0.10 # +/- 10%
    sensitivity_results = {'labels': [], 'low': [], 'high': []}
    
    for key, label in params_to_test:
        base_val = model.params[key]
        
        # Test -10%
        model.params[key] = base_val * (1 - perturbation)
        _, tte_low = model.simulate_discharge(base_load)
        change_low = ((tte_low - base_tte) / base_tte) * 100
        
        # Test +10%
        model.params[key] = base_val * (1 + perturbation)
        _, tte_high = model.simulate_discharge(base_load)
        change_high = ((tte_high - base_tte) / base_tte) * 100
        
        # Reset param
        model.params[key] = base_val
        
        sensitivity_results['labels'].append(label)
        sensitivity_results['low'].append(change_low)
        sensitivity_results['high'].append(change_high)
        print(f"  {label:<20}: -10% -> {change_low:>6.2f}% change | +10% -> {change_high:>6.2f}% change")

    # Plotting Tornado Chart
    labels = sensitivity_results['labels']
    y_pos = np.arange(len(labels))
    
    plt.figure(figsize=(10, 6))
    plt.barh(y_pos, sensitivity_results['low'], align='center', color='#ff9999', label='-10% Param')
    plt.barh(y_pos, sensitivity_results['high'], align='center', color='#66b3ff', label='+10% Param')
    plt.yticks(y_pos, labels)
    plt.axvline(0, color='black', linewidth=0.8)
    plt.xlabel('TTE Sensitivity (% Change)')
    plt.title('Tornado Plot: Sensitivity Analysis (Section 5)')
    plt.legend()
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    print("\n[Info] Generating Sensitivity Tornado Plot...")
    # plt.show() # Uncomment to see plot interactively
    plt.savefig('sensitivity_tornado.png')
    print("[Info] Plot saved as 'sensitivity_tornado.png'")

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    print("MCM 2026 - Team 2602412 - Battery Prediction Model")
    
    # 1. Run Demo Simulation
    print("\nRunning Demo: Heavy Gaming Scenario (S9)...")
    model = BatteryDigitalTwin()
    history, tte = model.simulate_discharge(power_load_watts=5.85) # S9 Load
    
    # Plot Discharge Curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['time_h'], history['voltage'], 'r-', linewidth=2)
    plt.title('Terminal Voltage vs Time')
    plt.xlabel('Time (Hours)')
    plt.ylabel('Voltage (V)')
    plt.grid(True)
    plt.axhline(3.0, color='k', linestyle='--', label='Cutoff')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['time_h'], history['temp_c'], 'b-', linewidth=2)
    plt.title('Device Temperature vs Time')
    plt.xlabel('Time (Hours)')
    plt.ylabel('Temperature (°C)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('discharge_curves.png')
    print(f"Simulation saved to 'discharge_curves.png'. Estimated TTE: {tte:.2f} hours")
    
    # 2. Run Validation
    validate_model()
    
    # 3. Run Sensitivity Analysis
    sensitivity_analysis_full()
