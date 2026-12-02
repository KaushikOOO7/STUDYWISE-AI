from pathlib import Path
from src.train_models import train_all

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    package = train_all(root / "student-mat.csv", root / "models", root / "reports")
    print("Models trained and saved.")
    print("Regression:", package["regression_metrics"])
    print("Classification:", package["classification_metrics"])
    print("Clusters:", package["cluster_summary"]["selected_k"], "silhouette", package["cluster_summary"]["silhouette"])
