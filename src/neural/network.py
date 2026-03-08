"""
Custom Neural Network implementation from scratch.
Uses backpropagation with gradient descent for self-learning.
"""

import numpy as np
import json
import os
from typing import List, Optional, Dict, Any


class NeuralNetwork:
    """
    A simple feedforward neural network with one hidden layer.
    Trains on TF-IDF feature vectors to learn document patterns.
    """
    
    def __init__(self, input_size: int, hidden_size: int = 64, output_size: int = 1,
                 learning_rate: float = 0.01, weights_path: Optional[str] = None):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights with Xavier initialization
        if weights_path and os.path.exists(weights_path):
            self.load_weights(weights_path)
        else:
            # Xavier initialization for better gradient flow
            self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
            self.b1 = np.zeros((1, hidden_size))
            self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
            self.b2 = np.zeros((1, output_size))
        
        self.weights_path = weights_path
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function with clipping for stability."""
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def _sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """Derivative of sigmoid."""
        return x * (1 - x)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation for hidden layer."""
        return np.maximum(0, x)
    
    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU."""
        return (x > 0).astype(float)
    
    def forward(self, X: np.ndarray) -> tuple:
        """
        Forward pass through the network.
        Returns output and cache for backpropagation.
        """
        # Input to hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._relu(self.z1)
        
        # Hidden to output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self._sigmoid(self.z2)
        
        return self.a2
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input features.
        Returns probability scores.
        """
        return self.forward(X)
    
    def predict_classes(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Make class predictions with threshold.
        """
        probabilities = self.predict(X)
        return (probabilities >= threshold).astype(int)
    
    def backward(self, X: np.ndarray, y: np.ndarray, output: np.ndarray):
        """
        Backpropagation to update weights.
        """
        m = X.shape[0]  # Number of samples
        
        # Output layer error
        output_error = y - output
        output_delta = output_error * self._sigmoid_derivative(output)
        
        # Hidden layer error
        hidden_error = np.dot(output_delta, self.W2.T)
        hidden_delta = hidden_error * self._relu_derivative(self.a1)
        
        # Update weights (gradient descent)
        self.W2 += self.learning_rate * np.dot(self.a1.T, output_delta) / m
        self.b2 += self.learning_rate * np.sum(output_delta, axis=0, keepdims=True) / m
        self.W1 += self.learning_rate * np.dot(X.T, hidden_delta) / m
        self.b1 += self.learning_rate * np.sum(hidden_delta, axis=0, keepdims=True) / m
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, 
              verbose: bool = True) -> Dict[str, List[float]]:
        """
        Train the neural network on provided data.
        Returns training history.
        """
        history = {'loss': [], 'accuracy': []}
        
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)[0] if len(X.shape) == 1 else self.forward(X)
            if len(output.shape) == 1:
                output = output.reshape(1, -1)
            
            # Calculate loss (binary cross-entropy)
            epsilon = 1e-15
            output_clipped = np.clip(output, epsilon, 1 - epsilon)
            loss = -np.mean(y * np.log(output_clipped) + (1 - y) * np.log(1 - output_clipped))
            history['loss'].append(float(loss))
            
            # Calculate accuracy
            predictions = self.predict_classes(X)
            accuracy = np.mean(predictions == y)
            history['accuracy'].append(float(accuracy))
            
            # Backward pass
            self.backward(X, y, output)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}")
        
        # Save weights after training
        if self.weights_path:
            self.save_weights(self.weights_path)
        
        return history
    
    def save_weights(self, filepath: str):
        """Save network weights to JSON file."""
        weights = {
            'W1': self.W1.tolist(),
            'b1': self.b1.tolist(),
            'W2': self.W2.tolist(),
            'b2': self.b2.tolist(),
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'learning_rate': self.learning_rate
        }
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(weights, f)
    
    def load_weights(self, filepath: str):
        """Load network weights from JSON file."""
        with open(filepath, 'r') as f:
            weights = json.load(f)
        
        self.W1 = np.array(weights['W1'])
        self.b1 = np.array(weights['b1'])
        self.W2 = np.array(weights['W2'])
        self.b2 = np.array(weights['b2'])
        self.input_size = weights['input_size']
        self.hidden_size = weights['hidden_size']
        self.output_size = weights['output_size']
        self.learning_rate = weights['learning_rate']
    
    def get_hidden_features(self, X: np.ndarray) -> np.ndarray:
        """
        Get the hidden layer activations (learned features).
        Useful for similarity matching.
        """
        self.forward(X)
        return self.a1
    
    def cosine_similarity(self, X1: np.ndarray, X2: np.ndarray) -> float:
        """Calculate cosine similarity between two feature vectors."""
        dot_product = np.dot(X1, X2)
        norm1 = np.linalg.norm(X1)
        norm2 = np.linalg.norm(X2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def find_similar(self, query_features: np.ndarray, 
                     stored_features: np.ndarray, 
                     top_k: int = 5) -> tuple:
        """
        Find most similar documents using learned features.
        """
        # Get hidden features for query
        query_hidden = self.get_hidden_features(query_features.reshape(1, -1))
        
        # Get hidden features for all stored documents
        similarities = []
        for i, doc_features in enumerate(stored_features):
            doc_hidden = self.get_hidden_features(doc_features.reshape(1, -1))
            sim = self.cosine_similarity(query_hidden.flatten(), doc_hidden.flatten())
            similarities.append((i, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        indices = [s[0] for s in similarities[:top_k]]
        scores = [s[1] for s in similarities[:top_k]]
        
        return indices, scores
