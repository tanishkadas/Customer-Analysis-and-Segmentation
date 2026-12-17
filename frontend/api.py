import requests

API_URL = "http://127.0.0.1:8000"

def upload_file(file):

    return {"file": (file.name, file.getvalue(), file.type)}

def inspect_api(file):

    response = requests.post(f"{API_URL}/inspect", files=upload_file(file))

    response.raise_for_status()
    return response.json()

def clean_api(file):

    response = requests.post(f"{API_URL}/clean", files=upload_file(file))

    response.raise_for_status()
    return response.json()

def compare_models_api(file):

    response = requests.post(f"{API_URL}/compare_models", files=upload_file(file))

    response.raise_for_status()
    return response.json()

def analyze_api(file, algorthim, n_clusters, eps, min_samples):
    response = requests.post(
        f"{API_URL}/analyze",
        files=upload_file(file),
        params={
            "algorithm": algorthim,
            "n_clusters": n_clusters,
            "eps": eps,
            "min_samples": min_samples,
        },
    )

    response.raise_for_status()
    return response.json()
