import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# remote uri daghubs
remote_uri = "https://dagshub.com/aashutoshkumarbhardwaj/mlflow.mlflow"
# IMPORTANT: use local storage (no server → no 403 error)
# load data
data = load_wine(as_frame=True)
df = data.frame

# regression target
y = df["alcohol"]
X = df.drop(columns=["alcohol"])

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run() as run:

    # params
    alpha = 0.5
    l1_ratio = 0.7

    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    model.fit(X_train, y_train)

    # predictions
    y_pred = model.predict(X_test)

    # metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # log
    mlflow.log_param("alpha", alpha)
    mlflow.log_param("l1_ratio", l1_ratio)

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    mlflow.sklearn.log_model(model, "model")

    print("RUN_ID:", run.info.run_id)