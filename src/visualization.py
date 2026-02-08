
import matplotlib.pyplot as plt
import numpy as np

def plot_heatmaps(xx, yy, grids, year, output_dir="output"):
    """
    Plots heatmaps for all parameters for a specific year.
    grids: dict {param: grid_values}
    """
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for param, grid in grids.items():
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, grid, cmap='viridis', levels=20)
        plt.colorbar(label=param)
        plt.title(f"{param} - {year}")
        plt.xlabel("Easting")
        plt.ylabel("Northing")
        
        # Save figure
        filename = f"{param}_{year}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

def plot_uncertainty(xx, yy, grids, output_dir="output"):
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for param, grid in grids.items():
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, grid, cmap='inferno', levels=20) # Inferno for uncertainty
        plt.colorbar(label=f"{param} Std. Dev.")
        plt.title(f"{param} Forecast Uncertainty (2030)")
        plt.xlabel("Easting")
        plt.ylabel("Northing")
        
        filename = f"{param}_2030_Uncertainty.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()
