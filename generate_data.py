import pandas as pd
import numpy as np

def generate_distillation_data(num_points=500):
    """
    Generates a synthetic dataset for a binary distillation column (Ethanol-Water).
    This mimics the data that would be generated from a DWSIM simulation.
    
    Inputs:
    - R: Reflux Ratio
    - xF: Feed Mole Fraction (Ethanol)
    - F: Feed Flowrate (kmol/hr)
    - q: Feed Thermal Condition (0=subcooled, 1=saturated)
    
    Outputs:
    - xD: Distillate Mole Fraction (Ethanol purity)
    - QR: Reboiler Duty (kW)
    """
    # Seed for reproducibility
    np.random.seed(42)

    # Input variable ranges based on the task description
    R = np.random.uniform(0.8, 5.0, num_points)
    xF = np.random.uniform(0.2, 0.95, num_points)
    F = np.random.uniform(70, 130, num_points) # Base case of 100 kmol/hr +/- 30%
    q = np.random.choice([0, 1], num_points, p=[0.3, 0.7]) # 0 for subcooled, 1 for saturated

    # --- Physically-inspired surrogate functions ---
    # These are simplified non-linear equations to model the real process.
    
    # 1. Model for Distillate Purity (xD)
    # Purity increases with R and xF, but with diminishing returns (logistic function shape).
    # Saturated feed (q=1) is more efficient, leading to higher purity.
    r_effect = 1 - np.exp(-1.5 * (R - 0.8))
    xf_effect = xF**0.5
    q_effect_xd = 1 + 0.02 * q # Small positive effect for saturated feed
    
    # Interaction term: Reflux is more effective at higher feed concentrations
    interaction_xd = 0.1 * (R / 5.0) * (xF / 0.95)
    
    # Base purity calculation
    base_xd = 0.98 * r_effect * xf_effect * q_effect_xd + interaction_xd
    
    # Add some noise to simulate model/measurement uncertainty
    noise_xd = np.random.normal(0, 0.015, num_points)
    xD = base_xd + noise_xd
    
    # Enforce physical bounds: 0 <= xD <= 1
    xD = np.clip(xD, xF, 1.0) # Purity cannot be lower than feed fraction, and not > 1
    xD = np.clip(xD, 0, 0.999) # Clip again to avoid perfect 1.0

    # 2. Model for Reboiler Duty (QR)
    # QR increases significantly with Feed Flowrate (F) and Reflux Ratio (R).
    # Subcooled feed (q=0) requires more energy to bring to boiling point.
    f_effect_qr = 25 * F
    r_effect_qr = (100 + 20*R + 5*R**2) * (F/100)
    q_effect_qr = 1500 * (1 - q) # Additional duty for subcooled feed
    
    # Base duty calculation
    base_qr = f_effect_qr + r_effect_qr + q_effect_qr
    
    # Add noise
    noise_qr = np.random.normal(0, 150, num_points)
    QR = base_qr + noise_qr
    
    # Enforce physical bounds: QR > 0
    QR = np.clip(QR, 500, None)

    # Create DataFrame
    df = pd.DataFrame({
        'R': R,
        'xF': xF,
        'F': F,
        'q': q,
        'xD': xD,
        'QR': QR
    })

    # Add some failed runs to simulate real data collection
    failed_indices = df.sample(frac=0.05).index
    df.loc[failed_indices, ['xD', 'QR']] = np.nan
    
    print(f"Generated {num_points} data points.")
    print(f"Introduced {len(failed_indices)} simulated failed runs (NaNs).")
    
    # Save to CSV
    df.to_csv('distill_data.csv', index=False)
    print("Successfully saved data to distill_data.csv")

if __name__ == '__main__':
    generate_distillation_data()