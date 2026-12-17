
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def inspect_data(df):

    print("Dataset Shape:", df.shape)
    print("\nColumn Names:", df.columns.tolist())
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nDuplicate Rows:", df.duplicated().sum())
    print("\nStatistical Summary:\n", df.describe().T)

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }


#checking data quality 

def check_data_quality(df):

    num = df.select_dtypes(include=['number']).columns.tolist()
    cat = df.select_dtypes(include=['object', 'category']).columns.tolist()

    missing = pd.DataFrame({
        "Missing Values": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2),
        "Unique Values": df.nunique()
    })

    outliers = []

    for col in num.columns:
        q1 = num[col].quantile(0.25)
        q3 = num[col].quantile(0.75)
        iqr = q3 - q1


        count = ((num[col] < (q1 - 1.5 * iqr)) | (num[col] > (q3 + 1.5 * iqr))).sum()

        outliers.append({
            'feature' : col, 
            'outlier_count' : count,
            'lower limit' : q1 - 1.5 * iqr,
            'upper limit' : q3 + 1.5 * iqr
        })

        outliers_df = pd.DataFrame(outliers)

        return missing, outliers_df


#cleaning the data 

def clean_data(df):

    df = df.copy()

    original_rows = len(df)

    df = df.drop_duplicates()

    df = df.dropna()

    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical missing values using mode
    categorical_cols = df.select_dtypes(exclude=np.number).columns

    for col in categorical_cols:

        if df[col].notna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    cleaned_rows = len(df)

    cleaning_report = {
        'original_rows' : original_rows,
        'cleaned_rows' : cleaned_rows,
        'duplicates_removed' : original_rows - cleaned_rows,
        'missing_values_removed' : df.isnull().sum().sum()
    }

def perform_eda(df):

    numeric = df.select_dtypes(include=np.number)

    summary = numeric.describe().T.reset_index()
    summary = summary.rename(columns={"index": "Feature"})

    correlation = numeric.corr().round(3)

    skewness = pd.DataFrame({
        "Feature": numeric.columns,
        "Skewness": numeric.skew().values
    })

    skewness["Distribution"] = skewness["Skewness"].apply(
        lambda x: "Highly Right Skewed" if x > 1 else
        "Highly Left Skewed" if x < -1 else
        "Approximately Symmetric"
    )

    return {
        "summary": summary,
        "correlation": correlation,
        "skewness": skewness
    }

def feature_engineering(df):

    df = df.copy()

    # Credit utilisation
    if "BALANCE" in df.columns and "CREDIT_LIMIT" in df.columns:

        df["CREDIT_UTILIZATION"] = np.where(
            df["CREDIT_LIMIT"] > 0,
            df["BALANCE"] / df["CREDIT_LIMIT"],
            0
        )

    # Average purchase value
    if "PURCHASES" in df.columns and "PURCHASES_TRX" in df.columns:

        df["AVERAGE_PURCHASE"] = np.where(
            df["PURCHASES_TRX"] > 0,
            df["PURCHASES"] / df["PURCHASES_TRX"],
            0
        )

    # Cash advance dependence
    if "CASH_ADVANCE" in df.columns and "PURCHASES" in df.columns:

        df["CASH_ADVANCE_RATIO"] = (
            df["CASH_ADVANCE"] /
            (df["CASH_ADVANCE"] + df["PURCHASES"] + 1)
        )

    # One-time purchase percentage
    if "ONEOFF_PURCHASES" in df.columns and "PURCHASES" in df.columns:

        df["ONEOFF_PURCHASE_RATIO"] = np.where(
            df["PURCHASES"] > 0,
            df["ONEOFF_PURCHASES"] / df["PURCHASES"],
            0
        )

    # Installment purchase percentage
    if "INSTALLMENTS_PURCHASES" in df.columns and "PURCHASES" in df.columns:

        df["INSTALLMENT_PURCHASE_RATIO"] = np.where(
            df["PURCHASES"] > 0,
            df["INSTALLMENTS_PURCHASES"] / df["PURCHASES"],
            0
        )

    # Payment to balance ratio
    if "PAYMENTS" in df.columns and "BALANCE" in df.columns:

        df["PAYMENT_BALANCE_RATIO"] = (
            df["PAYMENTS"] / (df["BALANCE"] + 1)
        )

    return df


#choosing preferred columns 

def select_features(df):

    preferred_features = [
        "BALANCE",
        "PURCHASES",
        "PURCHASES_FREQUENCY",
        "PURCHASES_TRX",
        "CASH_ADVANCE",
        "CASH_ADVANCE_FREQUENCY",
        "CREDIT_UTILIZATION",
        "AVERAGE_PURCHASE",
        "CASH_ADVANCE_RATIO",
        "ONEOFF_PURCHASE_RATIO",
        "INSTALLMENT_PURCHASE_RATIO",
        "PAYMENT_BALANCE_RATIO",
        "PRC_FULL_PAYMENT",
        "TENURE"
    ]

    features = [col for col in preferred_features if col in df.columns]

    if len(features) < 2:
        raise ValueError("At least two numerical customer features are required.")

    return features

def compare_models(df, features, max_clusters=6):

    X = df[features].fillna(df[features].median())


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    comparison = []

    for k in range(2, min(max_clusters + 1, len(df))):

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

        comparison.append({
            "Clusters": k,
            "Inertia": round(model.inertia_, 2),
            "Silhouette Score": round(silhouette_score(X_scaled, labels), 4),
            "Davies Bouldin": round(davies_bouldin_score(X_scaled, labels), 4)
        })

    return pd.DataFrame(comparison)


def run_clustering(df, features, algorithms='Kmeans', n_clusters=4, eps=0.5, min_samples=5):

    X = df[features].fillna(df[features].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if algorithms == 'Kmeans':
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

    if algorithms == 'DBSCAN':
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)

    if algorithms == 'Agglomerative':
        agglomerative = AgglomerativeClustering(n_clusters=n_clusters)
        labels = agglomerative.fit_predict(X_scaled)


    df['labels'] = labels

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(X_scaled)

    df['pc1'] = pca_result[:, 0]
    df['pc2'] = pca_result[:, 1]

    valid = labels != -1

    valid_labels = labels[valid]
    valid_data = X_scaled[valid]

    unique_labels = np.unique(valid_labels)

    silhouette = silhouette_score(valid_data, valid_labels)
    db_score = davies_bouldin_score(valid_data, valid_labels)
    ch_score = calinski_harabasz_score(valid_data, valid_labels)

    metrics = {
        "Algorithm": algorithms,
        "Number of Clusters": unique_labels,
        "Noise Points": int(np.sum(labels == -1)),
        "Silhouette Score": round(silhouette, 4) if silhouette is not None else None,
        "Davies Bouldin Score": round(db_score, 4) if db_score is not None else None,
        "Calinski Harabasz Score": round(ch_score, 2) if ch_score is not None else None,
        "PCA Variance": round(pca.explained_variance_ratio_.sum() * 100, 2)
    }

    return df, metrics, features, scaler, algorithms, pca


# segment profiling

def segment_profiling(df, features):

    features = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in ["Cluster", "PC1", "PC2"]
    ]

    customers = df[df["Cluster"] != -1]

    profiles = customers.groupby("Cluster")[features].mean()

    profiles["Customer Count"] = customers.groupby("Cluster").size()

    profiles["Customer Percentage"] = (
        profiles["Customer Count"] / len(df) * 100
    ).round(2)



    if "PURCHASES" in customers.columns:

        revenue = customers.groupby("Cluster")["PURCHASES"].sum()

        profiles["Total Purchases"] = revenue

        total_revenue = revenue.sum()

        profiles["Revenue Contribution"] = (
            revenue / total_revenue * 100 if total_revenue > 0 else 0
        )

    return profiles.reset_index()

# segment interpretation


def segment_interpretition(profiles):

    results = []

    for _, row in profiles.iterrows():

        name = 'General Customer'

        insights = []
        actions = []

        if 'PURCHASES' in profiles.columns and 'PURCHASE_FREQUENCY' in  profiles.columns:

            high_spending = row['PURCHASES'] > profiles['PURCHASES'].mean()
            high_frequency = row['PURCHASE_FREQUENCY'] > profiles['PURCHASE_FREQUENCY'].mean()


        if high_spending and high_frequency:
            insights.append(" High spending and frequent purchases.")


        elif high_spending and not high_frequency:

                name = "High-Spending Occasional Customers"
                insights.append("Higher spending but comparatively lower purchase frequency.")
                actions.append("Encourage repeat purchases through personalised offers.")

        elif not high_spending and high_frequency:

                name = "Frequent Low-Spending Customers"
                insights.append("Frequent purchases with comparatively lower spending.")
                actions.append("Consider bundles, cross-selling and product recommendations.")

        else :

                name = "Low-Spending Infrequent Customers" 
                insights.append("Lower spending and purchase frequency")
                actions.append("Test targetted promptions and loyalty programmes. Check campaigns returns for effectiveness")

        if "CREDIT_UTILIZATION" in profiles.columns:

            if row["CREDIT_UTILIZATION"] > profiles["CREDIT_UTILIZATION"].mean():

                insights.append("Higher credit utilization compared to other segments.")
                actions.append("Consider offering credit limit increases or financial advice.")

        if "CASH_ADVANCE_RATIO" in profiles.columns:

            if row['CASH_ADVANCE_RATIO'] > profiles['CASH_ADVANCE_RATIO'].mean():

                insights.append("Higher reliance on cash advances.")
                actions.append("Consider offering lower interest rates or alternative financial products. Provide payment education")

        results.append({
            "Cluster": int(row["Cluster"]),
            "Segment Name": name,
            "Insights": " ".join(insights),
            "Business Actions": " ".join(actions)
        })

    return pd.DataFrame(results)


def complete_analysis(df, algorithm="KMeans", n_clusters=4, eps=0.5, min_samples=5):

    validation = inspect_data(df)

    missing_report, outlier_report = check_data_quality(df)

    cleaned, cleaning_report = clean_data(df)

    eda = perform_eda(cleaned)

    engineered = feature_engineering(cleaned)

    features = select_features(engineered)

    customers, metrics, features, scaler, model, pca = run_clustering(
        engineered, algorithm, n_clusters, eps, min_samples
    )

    profiles = segment_profiling(customers)

    interpretations = segment_interpretition(profiles)

    return {
        "validation": validation,
        "cleaning_report": cleaning_report,
        "missing_report": missing_report,
        "outlier_report": outlier_report,
        "eda": eda,
        "customers": customers,
        "profiles": profiles,
        "interpretations": interpretations,
        "metrics": metrics,
        "features": features,
        "model": model,
        "scaler": scaler,
        "pca": pca
    }

