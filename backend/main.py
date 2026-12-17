from fastapi import FastAPI, UploadFile, File, HTTPException
import pandas as pd
import io

from backend.analysis import (
    inspect_data,
    check_data_quality,
    clean_data,
    compare_models,
    complete_analysis
)

app = FastAPI(title = 'Customer Intelligence API')

async def read_csv(file):

    contents = await file.read()

    try: 
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))

        elif file.filename.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}. Only CSV or Excel file supported")

    return df

@app.post("/inspect")

async def inspect(file: UploadFile = File(...)):
    df = await read_csv(file)
    result = inspect_data(df)
    missing, outliers = check_data_quality(df)

    return {
        'validating_data': result,
        'missing_values': missing,
        'outliers': outliers
    }

@app.post("/clean")
async def clean_dataset(file: UploadFile = File(...)):
    df = await read_csv(file)
    cleaned_df = clean_data(df)

    return {
        'cleaned_data': cleaned_df.to_dict(orient='records')
    }

@app.post("/compare_models")
async def compare_models(file: UploadFile = File(...)):
    df = await read_csv(file)
    cleaned, report = clean_data(df)

    from backend.analysis import feature_engineering, select_features

    engineered_features = feature_engineering(cleaned)
    selected_features = select_features(engineered_features)

    comparison_results = compare_models(selected_features)

    return {
        'model_comparison': comparison_results.to_dict(orient='records'),
    }

@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    algorithm: str = "kmeans",
    n_clusters: int = 4,
    eps: float = 0.5,
    min_samples: int = 5,
):
    df = await read_csv(file)

    try:
        results = complete_analysis(df, algorithm, n_clusters, eps, min_samples)

        customers = results["customers"]
        profiles = results["profiles"]

        return {
            "cleaning_report": results["cleaning_report"],
            "missing_report": results["missing_report"].to_dict(orient="records"),
            "outlier_report": results["outlier_report"].to_dict(orient="records"),
            "summary": results["eda"]["summary"].to_dict(orient="records"),
            "skewness": results["eda"]["skewness"].to_dict(orient="records"),
            "correlation": results["eda"]["correlation"].to_dict(),
            "customers": customers.replace({float("nan"): None}).to_dict(orient="records"),
            "profiles": profiles.replace({float("nan"): None}).to_dict(orient="records"),
            "interpretations": results["interpretations"].to_dict(orient="records"),
            "metrics": results["metrics"],
            "features": results["features"],
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

