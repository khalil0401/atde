
import os
import src.preprocessing as preprocessing
import src.spatial_model as spatial_model
import src.validation as validation
import src.visualization as visualization
import pandas as pd

def main():
    # Define paths
    base_dir = r"c:/Users/ATECH STORE/Desktop/Nouveau dossier"
    data_path = os.path.join(base_dir, "data.csv")
    output_dir = os.path.join(base_dir, "output")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("--- 1. Preprocessing ---")
    df = preprocessing.load_and_process_data(data_path)
    print("Data loaded and processed.")
    
    print("\n--- 2. Validation (LOOCV) ---")
    val_results = validation.validate_spatial_model(data_path)
    val_csv_path = os.path.join(output_dir, "validation_results.csv")
    val_results.to_csv(val_csv_path, index=False)
    print(f"Validation results saved to {val_csv_path}")
    print(val_results.groupby('Parameter')['RMSE'].mean())
    
    print("\n--- 3. Spatial Modeling & Forecasting ---")
    xx, yy, historical_grids, forecast_grids, uncertainty_grids = spatial_model.run_spatial_analysis(data_path)
    
    print("\n--- 4. Visualization ---")
    # Plot history
    years = sorted(list(historical_grids['SAR'].keys()))
    for year in years:
        # Construct grid dict for this year
        year_grids = {param: historical_grids[param][year] for param in historical_grids.keys()}
        visualization.plot_heatmaps(xx, yy, year_grids, year, output_dir)
        
    # Plot Forecast
    visualization.plot_heatmaps(xx, yy, forecast_grids, 2030, output_dir)
    visualization.plot_uncertainty(xx, yy, uncertainty_grids, output_dir)
    
    print("\n--- All Done! ---")
    print(f"Check {output_dir} for results.")

if __name__ == "__main__":
    main()
