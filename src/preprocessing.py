
import pandas as pd
import numpy as np

def load_and_process_data(filepath):
    """
    Loads groundwater data, cleans it, converts units, and calculates IWQ indices.
    """
    # Load data with correct separator
    df = pd.read_csv(filepath, sep=';')

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Molar masses (g/mol) and Valences
    # Element: (Molar Mass, Valence)
    chemical_props = {
        'Na': (22.99, 1),
        'K': (39.10, 1),
        'Mg': (24.305, 2),
        'Ca': (40.078, 2),
        'Cl': (35.45, 1),
        'SO4': (96.06, 2),
        'HCO3': (61.02, 1),
        'NO3': (62.00, 1)
    }

    # Convert mg/L to meq/L
    # meq/L = (mg/L) * valence / molar_mass
    for chem, (mass, valence) in chemical_props.items():
        if chem in df.columns:
            df[f'{chem}_meq'] = df[chem] * valence / mass
        else:
            print(f"Warning: Column {chem} not found in dataset.")

    # Calculate IWQ Indices (using meq/L values)
    # SAR = Na / sqrt((Ca + Mg)/2)
    try:
        df['SAR'] = df['Na_meq'] / np.sqrt((df['Ca_meq'] + df['Mg_meq']) / 2)
    except KeyError:
        print("Error: Missing columns for SAR calculation.")

    # Na% = (Na + K) / (Ca + Mg + Na + K) * 100
    try:
        numerator = df['Na_meq'] + df.get('K_meq', 0)
        denominator = df['Ca_meq'] + df['Mg_meq'] + df['Na_meq'] + df.get('K_meq', 0)
        df['Na_percent'] = (numerator / denominator) * 100
    except KeyError:
        print("Error: Missing columns for Na% calculation.")

    # MH (Magnesium Hazard) = (Mg / (Ca + Mg)) * 100
    try:
        df['MH'] = (df['Mg_meq'] / (df['Ca_meq'] + df['Mg_meq'])) * 100
    except KeyError:
        print("Error: Missing columns for MH calculation.")

    return df

if __name__ == "__main__":
    # Test local execution
    data_path = r"c:/Users/ATECH STORE/Desktop/Nouveau dossier/data.csv"
    processed_df = load_and_process_data(data_path)
    print("Processed Data Head:")
    print(processed_df[['ID', 'Year', 'SAR', 'Na_percent', 'MH']].head())
    print("\nColumns:", processed_df.columns.tolist())
