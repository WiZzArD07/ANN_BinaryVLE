# ann_vle_model.py

"""
This script trains an Artificial Neural Network (ANN) to model the Vapor-Liquid
Equilibrium (VLE) of the highly non-ideal Ethanol-Water system at atmospheric
pressure.

The workflow includes:
1.  Generating VLE data using the Wilson thermodynamic model.
2.  Preprocessing the data (splitting and normalization).
3.  Building, training, and evaluating a physics-constrained ANN.
4.  Detecting the azeotropic point using the trained model.
5.  Comparing the ANN's performance against Raoult's Law (an ideal baseline).
6.  Visualizing all results for a comprehensive analysis.
"""

# --- 1. IMPORT LIBRARIES ---
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


# --- 2. THERMODYNAMIC CONSTANTS AND FUNCTIONS ---

# System Pressure in kPa
P_SYS = 101.325

# Antoine Constants for log10(P_mmHg) = A - B / (T_C + C)
A1, B1, C1 = 8.20417, 1642.89, 230.300  # Ethanol (1)
A2, B2, C2 = 8.07131, 1730.63, 233.426  # Water (2)

# Wilson Parameters (cal/mol) for the Ethanol-Water system
V1, V2 = 58.68, 18.07   # Molar volumes (cm^3/mol)
R_GAS = 1.987           # Gas constant in cal/(mol*K)
a12, a21 = 345.51, 1533.33 # Energy parameters

def antoine_mmHg(T_C, A, B, C):
    """Calculates saturation pressure in mmHg using the Antoine equation."""
    return 10**(A - B / (T_C + C))

def mmHg_to_kPa(P_mmHg):
    """Converts pressure from mmHg to kPa."""
    return P_mmHg * (101.325 / 760.0)

def calculate_bubble_point(x1, initial_T_guess=85.0):
    """
    Calculates the bubble point temperature (T) and vapor mole fraction (y1)
    for a given liquid mole fraction (x1) using the Wilson model.

    Args:
        x1 (float): Mole fraction of component 1 (Ethanol).
        initial_T_guess (float): Initial guess for the temperature in Celsius.

    Returns:
        tuple: A tuple containing (Temperature, y1). Returns (None, None) on failure.
    """
    x2 = 1.0 - x1
    T = initial_T_guess
    for _ in range(100):  # Max 100 iterations for convergence
        T_K = T + 273.15
        
        # Calculate Wilson parameters (Lambda)
        L12 = (V2 / V1) * np.exp(-a12 / (R_GAS * T_K))
        L21 = (V1 / V2) * np.exp(-a21 / (R_GAS * T_K))

        # Calculate activity coefficients (gamma)
        ln_g1 = -np.log(x1 + L12 * x2) + x2 * (L12 / (x1 + L12 * x2) - L21 / (x2 + L21 * x1))
        ln_g2 = -np.log(x2 + L21 * x1) + x1 * (L21 / (x2 + L21 * x1) - L12 / (x1 + L12 * x2))
        g1, g2 = np.exp(ln_g1), np.exp(ln_g2)
        
        # Calculate saturation pressures
        P1_sat = mmHg_to_kPa(antoine_mmHg(T, A1, B1, C1))
        P2_sat = mmHg_to_kPa(antoine_mmHg(T, A2, B2, C2))
        
        # Check for convergence against system pressure
        P_calc = x1 * g1 * P1_sat + x2 * g2 * P2_sat
        error = P_calc - P_SYS
        if abs(error) < 0.01:
            y1 = (x1 * g1 * P1_sat) / P_SYS
            return T, y1
        
        # Update temperature guess using Newton-Raphson method
        dPdT = (x1 * g1 * P1_sat * (B1 * 2.303 * (T + C1)**-2)) + \
               (x2 * g2 * P2_sat * (B2 * 2.303 * (T + C2)**-2))
        if abs(dPdT) < 1e-6: break # Avoid division by zero
        T -= error / dPdT
        
    return None, None # Return None if convergence fails

def main():
    """Main function to run the entire VLE modeling workflow."""
    
    # --- 3. DATA GENERATION & PREPROCESSING ---
    print("\n[STEP 1/5] Generating and preprocessing VLE data...")
    start_time = time.time()
    
    # Define composition ranges with dense sampling near the azeotrope
    x1_values = np.concatenate([
        np.arange(0.002, 0.850, 0.005),   # Low concentration
        np.arange(0.850, 0.950, 0.0005), # Azeotropic region
        np.arange(0.950, 0.998, 0.002)    # High concentration
    ])
    
    # Generate data using the thermodynamic model
    data = [calculate_bubble_point(x1) for x1 in x1_values]
    vle_data = [[x1, T, P_SYS, y1] for x1, (T, y1) in zip(x1_values, data) if T is not None]
    df = pd.DataFrame(vle_data, columns=['x1', 'T', 'P', 'y1'])
    
    # Split data into training (70%), validation (15%), and test (15%) sets
    features = df[['x1', 'T', 'P']]
    labels = df[['y1']]
    X_train, X_temp, y_train, y_temp = train_test_split(features, labels, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Normalize data to the [0, 1] range using MinMaxScaler
    X_scaler = MinMaxScaler().fit(X_train)
    y_scaler = MinMaxScaler().fit(y_train)
    X_train_scaled = X_scaler.transform(X_train)
    X_val_scaled = X_scaler.transform(X_val)
    X_test_scaled = X_scaler.transform(X_test)
    y_train_scaled = y_scaler.transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)
    
    print(f"Data generation complete in {time.time() - start_time:.2f} seconds.")
    print(f"Generated {len(df)} data points. Split into {len(X_train)} train / {len(X_val)} val / {len(X_test)} test samples.")

    # --- 4. ANN MODEL TRAINING ---
    print("\n[STEP 2/5] Building and training the ANN...")
    start_time = time.time()
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(3,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        # Sigmoid activation enforces the [0, 1] physical bound of a mole fraction
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    # Use EarlyStopping to prevent overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    history = model.fit(
        X_train_scaled, y_train_scaled,
        epochs=150,
        validation_data=(X_val_scaled, y_val_scaled),
        callbacks=[early_stopping],
        batch_size=32,
        verbose=0 # Set to 1 to see epoch-by-epoch training progress
    )
    
    print(f"Model training complete in {time.time() - start_time:.2f} seconds.")

    # --- 5. MODEL EVALUATION AND AZEOTROPE DETECTION ---
    print("\n[STEP 3/5] Evaluating model and detecting azeotrope...")
    
    # Make predictions on the unseen test set
    y_pred_scaled = model.predict(X_test_scaled, verbose=0)
    y_pred_ann = y_scaler.inverse_transform(y_pred_scaled)
    y_actual = y_test.values
    
    # Calculate performance metrics
    rmse_ann = np.sqrt(mean_squared_error(y_actual, y_pred_ann))
    r2_ann = r2_score(y_actual, y_pred_ann)
    
    # Detect azeotrope using the ANN
    x1_search = np.linspace(0.85, 0.95, 500)
    y1_preds_azeo = []
    temps_azeo = []
    for x1_val in x1_search:
        T_val, _ = calculate_bubble_point(x1_val)
        if T_val:
            input_scaled = X_scaler.transform([[x1_val, T_val, P_SYS]])
            pred_scaled = model.predict(input_scaled, verbose=0)
            y1_preds_azeo.append(y_scaler.inverse_transform(pred_scaled)[0, 0])
            temps_azeo.append(T_val)
            
    diff = np.abs(x1_search[:len(y1_preds_azeo)] - y1_preds_azeo)
    azeotrope_idx = np.argmin(diff)
    azeotrope_x1 = x1_search[azeotrope_idx]
    azeotrope_T = temps_azeo[azeotrope_idx]

    # --- 6. BASELINE COMPARISON (RAOULT'S LAW) ---
    print("\n[STEP 4/5] Comparing with Raoult's Law baseline...")
    
    # Calculate Raoult's Law predictions on the test set
    P1_sat_raoult = mmHg_to_kPa(antoine_mmHg(X_test['T'], A1, B1, C1))
    y_pred_raoult = (X_test['x1'] * P1_sat_raoult) / P_SYS
    rmse_raoult = np.sqrt(mean_squared_error(y_actual, y_pred_raoult))
    
    # --- 7. RESULTS AND VISUALIZATION ---
    print("\n[STEP 5/5] Displaying final results and plots...")
    
    # Print quantitative results
    print("\n--- Model Performance on Test Set ---")
    print(f"{'Model':<25} {'RMSE':<15} {'R² Score':<15}")
    print("-" * 55)
    print(f"{'ANN':<25} {rmse_ann:<15.4f} {r2_ann:<15.4f}")
    print(f"{'Raoult’s Law (Ideal)':<25} {rmse_raoult:<15.4f} {'N/A':<15}")
    
    ref_x1, ref_T = 0.895, 78.2
    error_x1 = abs((azeotrope_x1 - ref_x1) / ref_x1) * 100
    error_T = abs((azeotrope_T - ref_T) / ref_T) * 100
    
    print("\n--- Azeotrope Detection Results ---")
    print(f"{'Parameter':<20} {'ANN Prediction':<20} {'Reference Value':<20} {'% Error':<10}")
    print("-" * 70)
    print(f"{'Composition (x₁)':<20} {azeotrope_x1:<20.4f} {ref_x1:<20.3f} {error_x1:<10.2f}%")
    print(f"{'Temperature (°C)':<20} {azeotrope_T:<20.2f} {ref_T:<20.1f} {error_T:<10.2f}%")

    # Generate plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle('ANN Model for Ethanol-Water VLE Analysis', fontsize=20)

    # 1. Training History
    axes[0, 0].plot(history.history['loss'], label='Training Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Model Training History', fontsize=14)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0, 0].legend()

    # 2. Parity Plot
    axes[0, 1].scatter(y_actual, y_pred_ann, alpha=0.7, edgecolors='k', label='Predictions')
    axes[0, 1].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Fit')
    axes[0, 1].set_title('Parity Plot on Test Data', fontsize=14)
    axes[0, 1].set_xlabel('Actual $y_1$', fontsize=12)
    axes[0, 1].set_ylabel('Predicted $y_1$ (ANN)', fontsize=12)
    axes[0, 1].set_aspect('equal', adjustable='box')
    axes[0, 1].legend()

    # 3. Azeotrope Detection
    axes[1, 0].plot(x1_search[:len(y1_preds_azeo)], y1_preds_azeo, 'b-', label='ANN Prediction ($y_1$)')
    axes[1, 0].plot(x1_search, x1_search, 'r--', label='Parity Line ($y_1 = x_1$)')
    axes[1, 0].plot(azeotrope_x1, azeotrope_x1, 'go', markersize=10, label=f'Azeotrope ({azeotrope_x1:.3f})')
    axes[1, 0].set_title('Azeotrope Detection using ANN', fontsize=14)
    axes[1, 0].set_xlabel('Liquid Mole Fraction ($x_1$)', fontsize=12)
    axes[1, 0].set_ylabel('Vapor Mole Fraction ($y_1$)', fontsize=12)
    axes[1, 0].legend()

    # 4. VLE Curve Comparison
    sorted_test_data = pd.DataFrame({'x1': X_test['x1'], 'y_actual': y_actual.flatten(), 'y_ann': y_pred_ann.flatten(), 'y_raoult': y_pred_raoult}).sort_values(by='x1')
    axes[1, 1].plot(sorted_test_data['x1'], sorted_test_data['y_actual'], 'b-', linewidth=4, alpha=0.8, label='Actual Data')
    axes[1, 1].plot(sorted_test_data['x1'], sorted_test_data['y_ann'], 'g.', markersize=6, label='ANN Prediction')
    axes[1, 1].plot(sorted_test_data['x1'], sorted_test_data['y_raoult'], 'r--', label="Raoult's Law")
    axes[1, 1].set_title('VLE Curve: Model Comparison', fontsize=14)
    axes[1, 1].set_xlabel('Liquid Mole Fraction ($x_1$)', fontsize=12)
    axes[1, 1].set_ylabel('Vapor Mole Fraction ($y_1$)', fontsize=12)
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == '__main__':
    main()