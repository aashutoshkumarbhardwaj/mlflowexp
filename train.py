import bentoml
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier

# load data
iris = datasets.load_iris()
X, y = iris.data, iris.target

# train model
model = RandomForestClassifier()
model.fit(X, y)

# save to bentoml
bentoml.sklearn.save_model("iris_clf", model)