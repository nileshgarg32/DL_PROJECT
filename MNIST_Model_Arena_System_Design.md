# MNIST Model Comparison System Design

## 1. Project Overview

The MNIST Model Comparison application is a web-based system for comparing two trained neural-network models on handwritten-digit recognition. Users upload a digit image through a graphical interface, and the system sends the image to a backend service that runs inference using both models.

The models being compared are:
- **NumPy CNN:** a neural network whose inference operations and learned parameters are implemented and stored through the NumPy-based workflow.
- **Keras CNN:** a trained model saved in the Keras `.keras` format, using the LeNet-5 architecture.

The system displays each model's predicted digit and prediction confidence, compares their probability distributions across digits 0–9, and reports overall accuracy measured on a common labeled test set.

## 2. Objectives

- Provide a simple interface for uploading handwritten digit images.
- Run the same input through both trained models.
- Present the predicted digit from each model.
- Show prediction confidence for the uploaded image.
- Compare class probabilities across all ten digit classes.
- Report the models' overall test accuracy using a shared evaluation dataset.
- Separate the user interface from the model-serving backend.
- Provide a clear and visually organized model-comparison experience.

## 3. Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| User interface | Streamlit | Image upload, result presentation, charts, metrics and interactions |
| Backend API | FastAPI | Receives requests, preprocesses input, invokes models and returns results |
| Keras model | TensorFlow / Keras | Loads and runs the trained LeNet-5 model |
| NumPy model | NumPy and Python pickle | Loads saved NumPy model parameters and performs inference |
| Image handling | Pillow | Opens, converts and resizes uploaded images |
| Data handling | NumPy | Image arrays, preprocessing and probability calculations |
| Communication | HTTP REST API | Transfers images and prediction results between Streamlit and FastAPI |

## 4. High-Level System Architecture

The system has three primary layers:

### 4.1 Presentation Layer — Streamlit

Streamlit is the user-facing application. It provides:
- Project title and introduction.
- Image-upload control.
- Uploaded-image preview.
- Model-comparison action.
- Separate result sections for the NumPy CNN and Keras CNN.
- Prediction confidence indicators.
- Probability-comparison chart.
- Overall test-accuracy display.
- Agreement or disagreement indicator.

### 4.2 Application Layer — FastAPI

FastAPI serves as the backend and model-inference layer. It:
- Accepts image-upload requests from the Streamlit application.
- Validates the uploaded file.
- Preprocesses the image to a format accepted by both models.
- Calls the NumPy CNN inference pipeline.
- Calls the Keras CNN inference pipeline.
- Returns predictions, confidence values and class probabilities.
- Provides a health-check endpoint.
- Can expose model evaluation results through an additional endpoint.

### 4.3 Model Layer

This layer contains the trained models and their inference logic.

**NumPy CNN**
- Loads the serialized parameters from the pickle file.
- Uses the saved convolutional and dense-layer parameters.
- Processes the preprocessed image.
- Produces probabilities for digits 0 through 9.
- Determines the predicted digit and its confidence.

**Keras LeNet-5**
- Loads the trained model from the `.keras` file.
- Accepts the preprocessed image in the model's expected input shape.
- Produces probabilities for digits 0 through 9.
- Determines the predicted digit and its confidence.

## 5. System Architecture Diagram

The system follows a frontend–backend architecture. Streamlit communicates with FastAPI over HTTP. FastAPI coordinates image preprocessing and inference using both models and returns structured results to the frontend.

### Logical components

1. User
2. Streamlit dashboard
3. FastAPI service
4. Image-preprocessing component
5. NumPy CNN inference component
6. Keras LeNet-5 inference component
7. Result-processing component
8. MNIST test-data evaluation component

## 6. Application Workflow

### Step 1 — Image Upload

The user selects an image of a handwritten digit through the Streamlit interface. The frontend displays a preview of the selected image.

### Step 2 — Request Submission

When the user initiates the comparison, Streamlit sends the image to the FastAPI prediction endpoint.

### Step 3 — Input Validation

The backend checks that the request contains an image file and that the image can be opened.

### Step 4 — Image Preprocessing

The backend prepares the image for inference. The preprocessing workflow includes:
- Conversion to grayscale.
- Resizing to the required image dimensions.
- Background and foreground handling where appropriate.
- Normalization of pixel intensities.
- Reshaping into the required model-input format.

The preprocessing rules must match the training-time input conventions as closely as possible. The Keras LeNet-5 workflow may require padding a 28×28 MNIST-style image to 32×32. The NumPy model's input dimensions and preprocessing must be handled according to its own training configuration.

### Step 5 — NumPy Model Inference

The backend passes the prepared image to the NumPy CNN. The model uses its saved learned parameters to calculate class probabilities. The class with the highest probability is selected as the predicted digit.

### Step 6 — Keras Model Inference

The same input image, prepared according to the Keras model's expected format, is passed to the trained LeNet-5 model. The model returns class probabilities, from which the predicted digit and confidence are derived.

### Step 7 — Result Processing

The backend organizes the outputs from both models. Each result includes:
- Predicted digit.
- Confidence associated with the predicted class.
- Probability for each digit class from 0 to 9.

### Step 8 — Response Delivery

FastAPI sends the result data to Streamlit in a structured response. Streamlit uses the returned information to update the dashboard.

### Step 9 — Dashboard Presentation

The frontend displays:
- The uploaded image.
- NumPy model prediction.
- Keras model prediction.
- Confidence of each prediction.
- Probability comparison across the ten classes.
- Whether both models predicted the same digit.

### Step 10 — Overall Model Evaluation

Overall accuracy is measured using labeled images from a common held-out MNIST test set. The same evaluation examples must be used for both models so their accuracy results can be compared fairly. These dataset-level metrics are distinct from the confidence values for a single uploaded image.

## 7. Image Preprocessing

Preprocessing is a critical part of the system because inconsistent input handling can affect predictions.

The preprocessing component is responsible for:
- Reading the uploaded image.
- Converting it to a grayscale image.
- Resizing it to the required dimensions.
- Handling image polarity when necessary, so the digit and background match the training convention.
- Scaling pixel values to the expected numerical range.
- Adding channel and batch dimensions as required by each model.

The NumPy CNN and Keras model may require different input shapes or transformations. The backend should preserve the model-specific preprocessing requirements rather than assuming both models have identical input formats.

## 8. Model Output and Comparison

### 8.1 NumPy CNN Output

The NumPy model returns a probability distribution across ten classes. The system selects the highest-probability class as the prediction and reports the associated probability as confidence.

### 8.2 Keras LeNet-5 Output

The Keras model returns probabilities across ten classes. The system selects the class with the highest probability and reports the associated probability as confidence.

### 8.3 Comparison Metrics

The interface compares:
- Predicted digit.
- Prediction confidence.
- Probability assigned to each class.
- Agreement between the predicted digits.
- Overall test accuracy of each model.

Confidence is the model's probability for its selected class. It is not the same as the model's overall accuracy and should not be interpreted as a guarantee that the prediction is correct.

## 9. Dashboard Design

The Streamlit interface is organized into the following sections.

### 9.1 Header

The header presents the application name, a brief description and the purpose of comparing the NumPy CNN and Keras LeNet-5.

### 9.2 Image Upload Section

This section allows users to upload a handwritten digit image. It displays the selected image and provides an action to start the comparison.

### 9.3 Model Result Cards

The results are presented side-by-side.

**NumPy CNN card**
- Model name.
- Predicted digit.
- Prediction confidence.

**Keras LeNet-5 card**
- Model name.
- Predicted digit.
- Prediction confidence.

### 9.4 Prediction Probability Visualization

A chart presents the predicted probabilities for digits 0–9 from both models. The chart allows users to compare how strongly each model assigns probability to each class.

### 9.5 Model Agreement Indicator

The dashboard indicates whether the models:
- Predicted the same digit, or
- Predicted different digits.

### 9.6 Overall Accuracy Section

This section displays the test accuracy for each model calculated on the same labeled test set. Accuracy values should be obtained through actual evaluation rather than being manually entered or inferred from an individual prediction.

## 10. API Design

### Prediction Endpoint

**Purpose:** Receive an image and return predictions from both models.

- Method: POST
- Endpoint: `/predict`
- Input: Uploaded image file
- Output: NumPy prediction, NumPy confidence, NumPy class probabilities, Keras prediction, Keras confidence and Keras class probabilities.

### Health-Check Endpoint

**Purpose:** Verify that the backend service is running.

- Method: GET
- Endpoint: `/health`
- Output: Service-status information.

### Model Evaluation Endpoint (Planned Extension)

**Purpose:** Provide model-wide evaluation metrics measured on a labeled test dataset.

- Method: GET
- Endpoint: `/metrics`
- Output: Test accuracy for each model, and optionally additional metrics such as precision, recall, F1-score and confusion matrices.

The evaluation endpoint is a planned extension unless it is explicitly implemented in the running backend.

## 11. Data Flow

1. The user uploads a digit image through Streamlit.
2. Streamlit sends the image to FastAPI.
3. FastAPI validates and preprocesses the image.
4. The prepared image is passed to the NumPy CNN.
5. The prepared image is passed to the Keras LeNet-5.
6. Each model generates a ten-class probability distribution.
7. FastAPI extracts the predicted class and associated confidence.
8. FastAPI returns the results to Streamlit.
9. Streamlit displays the predictions, confidence values and probability chart.
10. Separately, both models are evaluated on the shared MNIST test set to obtain overall accuracy.

## 12. Model Storage and Loading

The models are stored separately from the application code.

- **Keras model file:** `cnn.keras`
- **NumPy model file:** `numpy.pkl`

The backend loads both models during startup. This avoids repeatedly loading the model files for each prediction request and makes inference requests more efficient.

The pickle file must contain the parameter structure expected by the NumPy inference implementation. The Keras model must be compatible with the installed TensorFlow/Keras environment.

Pickle files should only be loaded from trusted sources because loading untrusted pickle files can execute malicious code.

## 13. Error Handling

The system should handle common errors, including:
- Unsupported file types.
- Invalid or corrupted image files.
- Missing model files.
- Model-loading failures.
- Incorrect NumPy parameter structure.
- Unexpected image dimensions.
- Backend unavailable or frontend unable to connect.
- Inference errors.

The interface should display understandable error messages rather than silently failing.

## 14. Deployment and Execution Environment

The application is intended to run locally during development.

### Requirements

- Python environment.
- TensorFlow and Keras.
- NumPy.
- FastAPI.
- Uvicorn.
- Streamlit.
- Pillow.
- Requests.
- Python multipart file-upload support.

### Runtime Components

The backend and frontend run as separate processes:
- FastAPI serves model inference and API requests.
- Streamlit serves the dashboard and user interactions.

Both services must be running for the complete application to function.

## 15. Limitations

- The models are trained for handwritten digit recognition, not general image classification.
- Images that differ significantly from MNIST-style digits may produce unreliable results.
- Image preprocessing can affect prediction quality.
- Confidence is not equivalent to overall accuracy or guaranteed correctness.
- The NumPy and Keras models may use different architectures and training settings, so the comparison reflects the models as trained rather than a controlled architecture-only experiment.
- Overall accuracy comparison requires a common labeled test set.
- The NumPy pickle must match the backend's expected parameter format.
- The initial system is designed for local development and may require additional security, deployment and performance measures for public use.

## 16. Future Enhancements

- Add a canvas for users to draw digits directly.
- Display confusion matrices for both models.
- Add precision, recall and F1-score comparisons.
- Include inference-time comparison.
- Provide downloadable prediction results.
- Add model selection and model-information panels.
- Support batch image predictions.
- Add responsive styling and deployment to a hosting platform.
- Include a reproducible shared test-set evaluation pipeline.

## 17. Conclusion

The MNIST Model Comparison application combines a Streamlit interface with a FastAPI backend to demonstrate and compare two trained CNN inference pipelines: a NumPy-based CNN and a Keras LeNet-5 model. Both models receive the same uploaded digit image and return a predicted class and class probabilities. The interface visualizes their results and allows the user to compare their predictions and confidence.

A separate shared-test-set evaluation provides a more meaningful comparison of overall model accuracy. The system demonstrates model serialization, backend API integration, image preprocessing, neural-network inference and interactive visualization in a single application.
