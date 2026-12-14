Task 2 - PyTorch Training Pipeline
Objective

To build and train a neural network using PyTorch with the Breast Cancer dataset.

Technologies Used
Python
PyTorch
Pandas
NumPy
Scikit-learn
Concepts Covered
Tensors and nn.Module
Custom Dataset and DataLoader
Feature Scaling
Training and Validation
Adam Optimizer
Early Stopping
Model Saving and Loading
Model Configuration
Input features: 30
Hidden layers: 64 and 32 neurons
Output: 1 neuron
Batch size: 32
Epochs: 40
Optimizer: Adam
Loss: BCEWithLogitsLoss
Execution

Install libraries:

bash
pip install torch numpy pandas scikit-learn


Run:

bash
py train.py

Results
Parameters: 4289
Best validation accuracy: 96.49%
Best epoch: 5
Reloaded accuracy: 96.49%
Logistic Regression accuracy: 98.25%
Conclusion

Successfully trained a PyTorch neural network using the Breast Cancer dataset. Saved and reloaded the model and compared its performance with Logistic Regression.