import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
 
# --- Configuration ---
# Create a directory to save plots
PLOTS_DIR = "plots"
if not os.path.exists(PLOTS_DIR):
    os.makedirs(PLOTS_DIR)

# --- 1. Data Loading and Preparation ---
def load_and_prepare_data(filepath='distill_data.csv'):
    """Loads, cleans, and splits the data."""
    df = pd.read_csv(filepath)
    
    # Clean data: remove failed runs
    df.dropna(inplace=True)
    
    # Define features (X) and targets (y)
    features = ['R', 'xF', 'F', 'q']
    targets = ['xD', 'QR']
    X = df[features]
    y = df[targets]
    
    # **Crucial for Evaluation**: Split data by an operating range (extrapolation test)
    # The model will not see any data where Reflux Ratio is between 3.5 and 4.5 during training.
    print("Splitting data to test generalization (extrapolation)...")
    train_val_df = df[(df['R'] < 3.5) | (df['R'] > 4.5)]
    test_df = df[(df['R'] >= 3.5) & (df['R'] <= 4.5)]
    
    X_train_val = train_val_df[features]
    y_train_val = train_val_df[targets]
    X_test = test_df[features]
    y_test = test_df[targets]
    
    # Standard train/validation split on the remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=42
    )
    
    print(f"Training data size: {len(X_train)}")
    print(f"Validation data size: {len(X_val)}")
    print(f"Held-out test set size (R in [3.5, 4.5]): {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

# --- 2. Model Training and Evaluation ---
def train_and_evaluate(model, X_train, y_train, X_val, y_val):
    """Trains a model and evaluates it on the validation set."""
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    
    # Enforce physical bounds on xD
    preds[:, 0] = np.clip(preds[:, 0], 0, 1) # xD is the first column
    
    # Calculate metrics for each target
    metrics = {}
    for i, target_name in enumerate(['xD', 'QR']):
        mae = mean_absolute_error(y_val.iloc[:, i], preds[:, i])
        rmse = np.sqrt(mean_squared_error(y_val.iloc[:, i], preds[:, i]))
        r2 = r2_score(y_val.iloc[:, i], preds[:, i])
        metrics[target_name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        
    return model, metrics

# --- 3. Plotting and Diagnostics ---
def plot_parity(y_true, y_pred, model_name):
    """Generates and saves parity plots (predicted vs. actual)."""
    plt.figure(figsize=(12, 5))
    
    # Plot for xD
    plt.subplot(1, 2, 1)
    plt.scatter(y_true['xD'], y_pred[:, 0], alpha=0.6)
    plt.plot([y_true['xD'].min(), y_true['xD'].max()], [y_true['xD'].min(), y_true['xD'].max()], '--', color='red')
    plt.title(f'{model_name} - Purity (xD) Parity Plot')
    plt.xlabel('Simulated (True) xD')
    plt.ylabel('Predicted xD')
    plt.grid(True)
    
    # Plot for QR
    plt.subplot(1, 2, 2)
    plt.scatter(y_true['QR'], y_pred[:, 1], alpha=0.6)
    plt.plot([y_true['QR'].min(), y_true['QR'].max()], [y_true['QR'].min(), y_true['QR'].max()], '--', color='red')
    plt.title(f'{model_name} - Reboiler Duty (QR) Parity Plot')
    plt.xlabel('Simulated (True) QR (kW)')
    plt.ylabel('Predicted QR (kW)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{model_name.replace(' ', '_')}_parity_plots.png"))
    plt.close()

def plot_residuals(X, y_true, y_pred, model_name):
    """Generates and saves residual plots vs. each input feature."""
    residuals_xD = y_true['xD'] - y_pred[:, 0]
    residuals_QR = y_true['QR'] - y_pred[:, 1]
    
    plt.figure(figsize=(16, 8))
    for i, feature in enumerate(X.columns):
        # xD Residuals
        plt.subplot(2, 4, i + 1)
        plt.scatter(X[feature], residuals_xD, alpha=0.5)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel(feature)
        plt.ylabel('xD Residuals')
        plt.title(f'xD Residuals vs {feature}')
        plt.grid(True)
        
        # QR Residuals
        plt.subplot(2, 4, i + 5)
        plt.scatter(X[feature], residuals_QR, alpha=0.5)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel(feature)
        plt.ylabel('QR Residuals')
        plt.title(f'QR Residuals vs {feature}')
        plt.grid(True)
        
    plt.suptitle(f'Residual Plots for {model_name}', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(PLOTS_DIR, f"{model_name.replace(' ', '_')}_residual_plots.png"))
    plt.close()

# --- 4. Physical Consistency Checks ---
def check_physical_consistency(model, model_name):
    """Performs sanity checks like monotonicity."""
    print(f"\n--- Running Physical Consistency Checks for {model_name} ---")
    
    # Monotonicity check: For fixed inputs, increasing R should generally increase xD.
    # We create a test grid where only R varies.
    R_range = np.linspace(1.0, 5.0, 50)
    # Fixed average values for other inputs
    xF_fixed = 0.5
    F_fixed = 100
    q_fixed = 1
    
    test_grid = pd.DataFrame({
        'R': R_range,
        'xF': [xF_fixed] * len(R_range),
        'F': [F_fixed] * len(R_range),
        'q': [q_fixed] * len(R_range)
    })
    
    predictions = model.predict(test_grid)
    xD_predictions = predictions[:, 0]
    
    # Check for violations (where xD decreases as R increases)
    violations = np.sum(np.diff(xD_predictions) < 0)
    print(f"Monotonicity Check (xD vs R): Found {violations} violations out of {len(R_range)-1} steps.")
    
    # Plot the result
    plt.figure(figsize=(7, 5))
    plt.plot(R_range, xD_predictions, 'o-')
    plt.title(f'Sensitivity of xD to R for {model_name}')
    plt.xlabel('Reflux Ratio (R)')
    plt.ylabel('Predicted Purity (xD)')
    plt.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, f"{model_name.replace(' ', '_')}_sensitivity_xD_vs_R.png"))
    plt.close()


def report_high_purity_metrics(model, X_test, y_test):
    """Reports metrics specifically for the high-purity region (xD >= 0.95)."""
    high_purity_indices = y_test[y_test['xD'] >= 0.95].index
    
    if len(high_purity_indices) == 0:
        print("No samples in the high-purity region of the test set.")
        return

    X_test_hp = X_test.loc[high_purity_indices]
    y_test_hp = y_test.loc[high_purity_indices]
    
    preds_hp = model.predict(X_test_hp)
    preds_hp[:, 0] = np.clip(preds_hp[:, 0], 0, 1)

    mae_hp = mean_absolute_error(y_test_hp['xD'], preds_hp[:, 0])
    rmse_hp = np.sqrt(mean_squared_error(y_test_hp['xD'], preds_hp[:, 0]))
    
    print(f"Metrics in high-purity region (xD >= 0.95): MAE={mae_hp:.4f}, RMSE={rmse_hp:.4f}")

# --- Main Execution Logic ---
def main():
    # Load and prep data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data()

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    # The models will now be trained on scaled data, so we need to wrap them in a pipeline
    # or transform test data before prediction. For simplicity, we manually transform here.
    
    # --- Define Models ---
    models = {
        "Polynomial Regression (Deg 3)": Pipeline([
            ('poly', PolynomialFeatures(degree=3, include_bias=False)),
            ('scaler', StandardScaler()), # Scale after creating polynomial features
            ('reg', LinearRegression())
        ]),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*20} Training {name} {'='*20}")
        
        # Train and get validation metrics
        trained_model, metrics = train_and_evaluate(model, X_train, y_train, X_val, y_val)
        results[name] = {'model': trained_model, 'metrics': metrics}
        
        print(f"Validation Metrics for {name}:")
        print(pd.DataFrame(metrics).round(4))
        
        # --- Run Diagnostics and Plots on the HELD-OUT TEST SET ---
        print(f"\n--- Evaluating {name} on Held-Out Test Set ---")
        test_preds = trained_model.predict(X_test)
        test_preds[:, 0] = np.clip(test_preds[:, 0], 0, 1)
        
        # Calculate test metrics
        test_metrics = {}
        for i, target_name in enumerate(['xD', 'QR']):
            mae = mean_absolute_error(y_test.iloc[:, i], test_preds[:, i])
            rmse = np.sqrt(mean_squared_error(y_test.iloc[:, i], test_preds[:, i]))
            r2 = r2_score(y_test.iloc[:, i], test_preds[:, i])
            test_metrics[target_name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        
        print("Held-Out Test Set Metrics:")
        print(pd.DataFrame(test_metrics).round(4))
        
        # Generate plots
        plot_parity(y_test, test_preds, name)
        plot_residuals(X_test, y_test, test_preds, name)
        print(f"Saved parity and residual plots for {name} in '{PLOTS_DIR}/' directory.")

        # Physical consistency checks
        check_physical_consistency(trained_model, name)
        
        # Error slices for high-purity region
        report_high_purity_metrics(trained_model, X_test, y_test)

if __name__ == '__main__':
    main()