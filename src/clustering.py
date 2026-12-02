import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from .config import CLUSTER_FEATURES, FEATURE_LABELS, RANDOM_STATE
from .preprocessing import make_preprocessor, split_feature_types


def train_clustering(df: pd.DataFrame) -> dict:
    inputs = df[CLUSTER_FEATURES]
    preprocessor = make_preprocessor(CLUSTER_FEATURES)
    transformed = preprocessor.fit_transform(inputs)
    scores, candidates = [], {}
    with threadpool_limits(limits=1):
        for k in range(1, min(8, len(df) - 1) + 1):
            model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit(transformed)
            groups = len(set(model.labels_))
            if groups != k:
                break
            silhouette = float(silhouette_score(transformed, model.labels_)) if k > 1 else None
            scores.append({"Clusters": k, "Inertia": float(model.inertia_), "Silhouette": silhouette})
            if silhouette is not None:
                candidates[k] = model
        if not candidates:
            raise ValueError("Clustering requires enough distinct behavioural profiles.")
        diagnostics = pd.DataFrame(scores)
        best_k = int(diagnostics.loc[diagnostics["Silhouette"].idxmax(), "Clusters"])
        model = candidates[best_k]
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        coordinates = pca.fit_transform(transformed)

    numeric, categorical = split_feature_types(CLUSTER_FEATURES)
    profile_inputs = inputs[numeric].join(inputs[categorical].apply(lambda col: col.map({"yes": 1.0, "no": 0.0})))
    # Compare clusters to cohort means on standardised scales, then describe the largest deviations.
    groups = profile_inputs.assign(Cluster=model.labels_).groupby("Cluster")
    means = groups.mean()
    deviations = (means - profile_inputs.mean()) / profile_inputs.std().replace(0, 1)
    descriptions = []
    for cluster, differences in deviations.iterrows():
        order = differences.dropna().abs().nlargest(2).index
        traits = [
            f"{'Higher' if differences[name] > 0 else 'Lower'} {FEATURE_LABELS[name].lower()}"
            for name in order if abs(differences[name]) >= 0.1
        ]
        descriptions.append({
            "Cluster": cluster,
            "Profile": " · ".join(traits) if traits else "Near cohort averages",
            "Count": int(groups.size()[cluster]),
        })
    distribution = pd.DataFrame(descriptions)
    profiles = means.rename(columns={name: f"{FEATURE_LABELS[name]} (yes share)" for name in categorical})
    profiles = profiles.rename(columns={name: FEATURE_LABELS[name] for name in numeric}).reset_index()
    pca_df = pd.DataFrame({"PC1": coordinates[:, 0], "PC2": coordinates[:, 1], "Cluster": model.labels_})
    return {
        "preprocessor": preprocessor, "model": model, "pca_transformer": pca,
        "features": CLUSTER_FEATURES, "cluster_count": best_k, "distribution": distribution,
        "profiles": profiles, "diagnostics": diagnostics, "pca": pca_df,
        "pca_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(diagnostics.loc[diagnostics["Clusters"].eq(best_k), "Silhouette"].iloc[0]),
    }
