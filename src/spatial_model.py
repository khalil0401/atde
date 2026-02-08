
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from . import preprocessing

def generate_grid(df, resolution=100):
    """
    Generates a regular spatial grid based on the bounds of the provided data.
    """
    x_min, x_max = df['Easting'].min(), df['Easting'].max()
    y_min, y_max = df['Northing'].min(), df['Northing'].max()
    
    # Add buffer
    buffer_x = (x_max - x_min) * 0.1
    buffer_y = (y_max - y_min) * 0.1
    
    grid_x = np.linspace(x_min - buffer_x, x_max + buffer_x, resolution)
    grid_y = np.linspace(y_min - buffer_y, y_max + buffer_y, resolution)
    
    xx, yy = np.meshgrid(grid_x, grid_y)
    return xx, yy

def interpolate_year(df, year, parameter, grid_x, grid_y):
    """
    Interpolates a parameter for a specific year using Random Forest.
    Returns the grid of interpolated values.
    """
    df_year = df[df['Year'] == year]
    
    if len(df_year) < 3:
        print(f"Warning: Not enough data points for year {year} (n={len(df_year)}). Skipping.")
        return np.zeros_like(grid_x)
    
    X = df_year[['Easting', 'Northing']].values
    y = df_year[parameter].values
    
    # Using Random Forest for robustness with small sample size and potential non-linearity
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Predict on grid
    grid_points = np.c_[grid_x.ravel(), grid_y.ravel()]
    z_pred = model.predict(grid_points)
    
    return z_pred.reshape(grid_x.shape)

def forecast_pixel_gpr(years, values, target_year=2030):
    """
    Forecasts a single pixel's value to target_year using Gaussian Process Regression.
    """
    X = np.array(years).reshape(-1, 1)
    y = np.array(values)
    
    # Kernel: RBF + White Noise (to handle noise/uncertainty)
    kernel = C(1.0) * RBF(length_scale=10.0) + WhiteKernel(noise_level=1.0)
    
    # Normalize y for better GPR performance (optional but recommended)
    y_mean = np.mean(y)
    y_std = np.std(y) if np.std(y) > 0 else 1.0
    y_norm = (y - y_mean) / y_std
    
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=0, normalize_y=False)
    gp.fit(X, y_norm)
    
    X_target = np.array([[target_year]])
    y_pred_norm, sigma_norm = gp.predict(X_target, return_std=True)
    
    y_pred = y_pred_norm * y_std + y_mean
    
    return y_pred[0], sigma_norm[0] # Return prediction and uncertainty

def run_spatial_analysis(data_path, output_dir="output"):
    df = preprocessing.load_and_process_data(data_path)
    
    # Parameters to analyze
    params = ['SAR', 'Na_percent', 'MH', 'CE'] # CE is likely Salinity
    
    # Generate Grid
    xx, yy = generate_grid(df, resolution=30) # Reduced resolution for speed
    
    results = {}
    
    # 1. Spatiotemporal Interpolation (Historical)
    years = sorted(df['Year'].unique())
    print(f"Processing years: {years}")
    
    historical_grids = {param: {} for param in params}
    
    for param in params:
        print(f"Interpolating {param}...")
        for year in years:
            grid_val = interpolate_year(df, year, param, xx, yy)
            historical_grids[param][year] = grid_val
            
    # 2. Forecasting to 2030
    forecast_grids = {param: np.zeros_like(xx) for param in params}
    uncertainty_grids = {param: np.zeros_like(xx) for param in params}
    
    print("Forecasting to 2030 (this may take a moment)...")
    for param_idx, param in enumerate(params):
        print(f"[{param_idx+1}/{len(params)}] Forecasting {param}...")
        # Stack years: (n_years, rows, cols)
        grids_stack = np.array([historical_grids[param][y] for y in years])
        
        # Iterate over pixels
        rows, cols = xx.shape
        total_pixels = rows * cols
        for r in range(rows):
            if r % 5 == 0:
                print(f"  Row {r}/{rows}")
            for c in range(cols):
                pixel_values = grids_stack[:, r, c]
                # If all zero (masked), skip
                if np.all(pixel_values == 0):
                    continue
                
                # Use fewer restarts for speed
                pred, sigma = forecast_pixel_gpr(years, pixel_values, target_year=2030)
                forecast_grids[param][r, c] = pred
                uncertainty_grids[param][r, c] = sigma
                
    return xx, yy, historical_grids, forecast_grids, uncertainty_grids

if __name__ == "__main__":
    # Test
    data_path = r"c:/Users/ATECH STORE/Desktop/Nouveau dossier/data.csv"
    xx, yy, hist, fore, unc = run_spatial_analysis(data_path)
    print("Forecasting complete.")
    print("2030 SAR Grid Max:", np.max(fore['SAR']))
