"""
Neural Network module for self-learning AI system.
Each domain/category gets its own neural network trained on TF-IDF features.
"""

from .network import NeuralNetwork
from .trainer import NetworkTrainer

__all__ = ['NeuralNetwork', 'NetworkTrainer']
