
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, r2_score
from . import preprocessing

def validate_spatial_model(data_path):
    df = preprocessing.load_and_process_data(data_path)
    
    params = ['SAR', 'Na_percent', 'MH', 'CE']
    years = sorted(df['Year'].unique())
    
    results = []
    
    for param in params:
        for year in years:
            df_year = df[df['Year'] == year]
            
            if len(df_year) < 3:
                continue
                
            X = df_year[['Easting', 'Northing']].values
            y = df_year[param].values
            
            loo = LeaveOneOut()
            y_true, y_pred = [], []
            
            for train_index, test_index in loo.split(X):
                X_train, X_test = X[train_index], X[test_index]
                y_train, y_test = y[train_index], y[test_index]
                
                # Using Random Forest as in spatial_model.py
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                pred = model.predict(X_test)
                
                y_true.append(y_test[0])
                y_pred.append(pred[0])
                
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            
            results.append({
                'Parameter': param,
                'Year': year,
                'RMSE': rmse,
                'R2': r2,
                'Samples': len(y)
            })
            
    return pd.DataFrame(results)

if __name__ == "__main__":
    data_path = r"c:/Users/ATECH STORE/Desktop/Nouveau dossier/data.csv"
    validation_results = validate_spatial_model(data_path)
    print("LOOCV Validation Results:")
    print(validation_results)
    
    # Save results
    validation_results.to_csv("validation_results.csv", index=False)
