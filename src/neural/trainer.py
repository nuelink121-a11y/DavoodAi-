"""
Network Trainer - Handles training and continuous learning for neural networks.
"""

import numpy as np
import os
from typing import List, Dict, Tuple, Optional
from .network import NeuralNetwork


class NetworkTrainer:
    """
    Manages neural network training with continuous learning capabilities.
    Each domain/category has its own neural network.
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.networks: Dict[str, NeuralNetwork] = {}
        self.feature_dims: Dict[str, int] = {}
    
    def _get_network_path(self, domain: str, category: str) -> str:
        """Get file path for network weights."""
        category_dir = os.path.join(self.models_dir, domain)
        os.makedirs(category_dir, exist_ok=True)
        return os.path.join(category_dir, f"{category}_network.json")
    
    def get_or_create_network(self, domain: str, category: str, 
                               input_size: int, hidden_size: int = 64) -> NeuralNetwork:
        """
        Get existing network or create new one for domain/category.
        """
        key = f"{domain}:{category}"
        
        if key in self.networks:
            return self.networks[key]
        
        weights_path = self._get_network_path(domain, category)
        
        # Check if network exists on disk
        if os.path.exists(weights_path):
            network = NeuralNetwork(
                input_size=input_size,
                hidden_size=hidden_size,
                output_size=1,
                weights_path=weights_path
            )
            print(f"Loaded existing network for {domain}/{category}")
        else:
            network = NeuralNetwork(
                input_size=input_size,
                hidden_size=hidden_size,
                output_size=1,
                weights_path=weights_path
            )
            print(f"Created new network for {domain}/{category}")
        
        self.networks[key] = network
        self.feature_dims[key] = input_size
        
        return network
    
    def train_on_documents(self, domain: str, category: str,
                           features: np.ndarray, labels: np.ndarray,
                           epochs: int = 100, learning_rate: float = 0.01) -> Dict:
        """
        Train neural network on document features.
        Features should be TF-IDF vectors, labels indicate relevance (0 or 1).
        """
        key = f"{domain}:{category}"
        input_size = features.shape[1] if len(features.shape) > 1 else len(features)
        
        network = self.get_or_create_network(domain, category, input_size)
        network.learning_rate = learning_rate
        
        # Expand labels if needed
        if len(labels.shape) == 1:
            labels = labels.reshape(-1, 1)
        
        print(f"Training network for {domain}/{category} with {len(features)} samples...")
        history = network.train(features, labels, epochs=epochs, verbose=True)
        
        return {
            'domain': domain,
            'category': category,
            'final_loss': history['loss'][-1] if history['loss'] else None,
            'final_accuracy': history['accuracy'][-1] if history['accuracy'] else None,
            'samples_trained': len(features)
        }
    
    def incremental_train(self, domain: str, category: str,
                          new_features: np.ndarray, new_labels: np.ndarray,
                          epochs: int = 20, learning_rate: float = 0.005):
        """
        Incrementally train on new data (continuous learning).
        Uses lower learning rate to avoid catastrophic forgetting.
        """
        key = f"{domain}:{category}"
        
        if key not in self.networks:
            raise ValueError(f"No network found for {domain}/{category}. Train first.")
        
        network = self.networks[key]
        network.learning_rate = learning_rate
        
        if len(new_labels.shape) == 1:
            new_labels = new_labels.reshape(-1, 1)
        
        print(f"Incremental training for {domain}/{category}...")
        history = network.train(new_features, new_labels, epochs=epochs, verbose=True)
        
        return {
            'domain': domain,
            'category': category,
            'new_samples': len(new_features),
            'loss': history['loss'][-1] if history['loss'] else None
        }
    
    def predict_relevance(self, domain: str, category: str, 
                          features: np.ndarray) -> np.ndarray:
        """
        Predict relevance scores for documents in a category.
        """
        key = f"{domain}:{category}"
        
        if key not in self.networks:
            # If no network, return uniform scores
            return np.ones(len(features)) * 0.5
        
        network = self.networks[key]
        
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        return network.predict(features).flatten()
    
    def find_similar_documents(self, domain: str, category: str,
                                query_features: np.ndarray,
                                stored_features: np.ndarray,
                                top_k: int = 5) -> Tuple[List[int], List[float]]:
        """
        Find most similar documents using neural network features.
        """
        key = f"{domain}:{category}"
        
        if key not in self.networks:
            # Fallback to simple cosine similarity
            return self._simple_similarity_search(query_features, stored_features, top_k)
        
        network = self.networks[key]
        return network.find_similar(query_features, stored_features, top_k)
    
    def _simple_similarity_search(self, query: np.ndarray, 
                                   documents: np.ndarray,
                                   top_k: int) -> Tuple[List[int], List[float]]:
        """Fallback similarity search without neural network."""
        similarities = []
        
        if len(documents.shape) == 1:
            documents = documents.reshape(1, -1)
        
        for i, doc in enumerate(documents):
            sim = self._cosine_similarity(query, doc)
            similarities.append((i, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        indices = [s[0] for s in similarities[:top_k]]
        scores = [s[1] for s in similarities[:top_k]]
        
        return indices, scores
    
    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot / (norm1 * norm2))
    
    def get_network_info(self, domain: str, category: str) -> Optional[Dict]:
        """Get information about a trained network."""
        key = f"{domain}:{category}"
        
        if key not in self.networks:
            return None
        
        network = self.networks[key]
        
        return {
            'domain': domain,
            'category': category,
            'input_size': network.input_size,
            'hidden_size': network.hidden_size,
            'output_size': network.output_size,
            'learning_rate': network.learning_rate,
            'weights_path': network.weights_path
        }
    
    def list_all_networks(self) -> List[Dict]:
        """List all trained networks."""
        networks = []
        for key in self.networks:
            domain, category = key.split(':')
            info = self.get_network_info(domain, category)
            if info:
                networks.append(info)
        return networks
