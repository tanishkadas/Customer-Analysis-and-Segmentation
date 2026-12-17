import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Customer Intelligence Dashboard", page_icon="📊", layout="wide")

st.title("Customer Intelligence Dashboard")
st.caption("Visualising customer behaviour to identify high-value segments")


if 'analysis' not in st.session_state:
    st.info("Upload dataset and run analysis to view insights.")
    st.stop()


results = st.session_state['analysis']

customers = pd.DataFrame(results['customers'])
profiles = pd.DataFrame(results['profiles'])
interpretations = pd.DataFrame(results['interpretations'])
metrics = pd.DataFrame(results['metrics'])

total_customers = len(customers)
total_clusters = metrics['n_clusters']
average_spending = customers['PURCHASE_AMOUNT'].mean()
average_frequency = customers['PURCHASE_FREQUENCY'].mean()

# performance indicators 

c1,c2,c3,c4 = st.columns(4)

c1.metric("total customers", total_customers)
c2.metric("total clusters", total_clusters)
c3.metric("average spending", average_spending)
c4.metric("average frequency", average_frequency)

st.divider()

# sidebar filters 

st.sidebar.header(" Dahsboard Filters")

clusters = sorted(customers['cluster'].unique())

selected_clusters = st.sidebar.multiselect("Select clusters", 
                                           clusters, default = clusters)

filtered_customers = customers[customers['cluster'].isin(selected_clusters)]


left, right = st.columns(2)

with left: 

    st.subheader("Customer Segmentation")

    distribution = filtered_customers['cluster'].value_counts().reset_index()
    distribution.columns = ['Cluster', 'Customers']

    fig = px.pie(distribution, names="Cluster", values="Customers", hole=0.4)
    st.plotly_chart(fig, use_container_width=True)


with right:

    st.subheader("Customer Behaviour Clusters")

    fig = px.scatter(
        filtered_customers,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data=["CUST_ID"] if "CUST_ID" in filtered_customers.columns else None,
        title="PCA Customer Segmentation"
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()

# segment profiles 

st.subheader("Segment Profiles")

st.dataframe(profiles, use_container_width=True)

# revenue analysis

if "Revenue Contribution" in profiles.columns:

    st.subheader("Revenue Contribution by Segment")

    revenue_fig = px.bar(
        profiles,
        x="Cluster",
        y="Revenue Contribution",
        title="Revenue Contribution by Segment",
        text="Revenue Contribution"
    )
    st.plotly_chart(revenue_fig, use_container_width=True)


#Customer Behaviour Comparison

st.subheader("Customer Behaviour Analysis and Comparison")

available_features = [
    col for col in ["BALANCE",
    "PURCHASES",
    "PURCHASES_FREQUENCY",
    "CASH_ADVANCE",
    "CREDIT_UTILIZATION",
    "AVERAGE_PURCHASE",
    "PRC_FULL_PAYMENT"
] if col in profiles.columns]

if available_features:

    selected_features = st.selectbox("Select Behabioural Metrics", available_features)

    fig = px.bar(
        profiles,
        x="Cluster",
        y=selected_features,
        title=f"{selected_features} by Segment",
        text=selected_features
    )
    st.plotly_chart(fig, use_container_width=True)



# ==========================================
# 8. BUSINESS INSIGHTS
# ==========================================

st.divider()
st.subheader("Segment Insights and Recommended Actions")

for _, row in interpretations.iterrows():

    with st.expander(f"Cluster {row['Cluster']} – {row['Segment Name']}"):

        st.write("**Customer Behaviour:**", row["Insights"])
        st.write("**Recommended Business Action:**", row["Business Actions"])


# ==========================================
# 9. TOP CUSTOMERS
# ==========================================

st.divider()
st.subheader("Top Customers by Purchase Value")

if "PURCHASES" in customers.columns:

    top_customers = customers.sort_values("PURCHASES", ascending=False).head(10)

    display_cols = [col for col in ["CUST_ID", "Cluster", "PURCHASES", "BALANCE", "PURCHASES_FREQUENCY"] if col in top_customers.columns]

    st.dataframe(top_customers[display_cols], use_container_width=True, hide_index=True)



st.divider()
st.subheader("Clustering Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Silhouette Score", metrics["Silhouette Score"] if metrics["Silhouette Score"] is not None else "N/A")
c2.metric("Davies-Bouldin Score", metrics["Davies Bouldin Score"] if metrics["Davies Bouldin Score"] is not None else "N/A")
c3.metric("PCA Variance Retained", f"{metrics['PCA Variance']}%")
