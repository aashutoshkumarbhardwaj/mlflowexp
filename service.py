import bentoml
from typing import List

@bentoml.service(name="iris_service")
class IrisService:
    # Declare the model reference so BentoML packages it when building
    iris_model = bentoml.models.get("iris_clf:latest")

    def __init__(self):
        # Load the standard scikit-learn model directly into memory
        self.model = bentoml.sklearn.load_model(self.iris_model)

    @bentoml.api  # ✅ NEW syntax (NO input/output descriptors)
    def predict(self, input_data: List[List[float]]) -> List[int]:
        # Predict and convert the numpy array to a list to match the return type
        return self.model.predict(input_data).tolist()