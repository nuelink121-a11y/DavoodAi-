"""
Feature Extractor - TF-IDF feature extraction for neural network training.
"""

import numpy as np
import re
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class FeatureExtractor:
    """
    Extract TF-IDF features from text for neural network input.
    """
    
    def __init__(self, max_features: int = 1000, min_df: int = 2, max_df: float = 0.95):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None
        self.vocabulary_ = None
        self.is_fitted = False
    
    def fit(self, documents: List[str]):
        """
        Fit the TF-IDF vectorizer on a corpus of documents.
        """
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words='english',
            ngram_range=(1, 2),  # Use unigrams and bigrams
            sublinear_tf=True  # Apply sublinear TF scaling
        )
        
        self.vectorizer.fit(documents)
        self.vocabulary_ = self.vectorizer.vocabulary_
        self.is_fitted = True
        
        print(f"Feature extractor fitted with {len(self.vocabulary_)} features")
        return self
    
    def transform(self, documents: List[str]) -> np.ndarray:
        """
        Transform documents to TF-IDF feature vectors.
        """
        if not self.is_fitted:
            raise ValueError("Feature extractor must be fitted before transform")
        
        return self.vectorizer.transform(documents).toarray()
    
    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """
        Fit and transform in one step.
        """
        self.fit(documents)
        return self.transform(documents)
    
    def transform_single(self, text: str) -> np.ndarray:
        """
        Transform a single document.
        """
        return self.transform([text])[0]
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features."""
        if not self.is_fitted:
            return []
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_vector_size(self) -> int:
        """Get the size of feature vectors."""
        return self.max_features


class SemanticFeatureExtractor(FeatureExtractor):
    """
    Enhanced feature extractor with additional semantic features.
    """
    
    def __init__(self, max_features: int = 1000, min_df: int = 2, max_df: float = 0.95):
        super().__init__(max_features, min_df, max_df)
        self.entity_keywords = self._load_entity_keywords()
    
    def _load_entity_keywords(self) -> Dict[str, List[str]]:
        """Load keywords for entity recognition."""
        return {
            'person': ['person', 'people', 'individual', 'founder', 'ceo', 'president', 'author'],
            'organization': ['company', 'corporation', 'organization', 'inc', 'llc', 'ltd', 'group'],
            'location': ['city', 'country', 'location', 'region', 'state', 'province', 'building'],
            'date': ['date', 'time', 'year', 'month', 'day', 'today', 'yesterday', 'tomorrow'],
            'number': ['number', 'percent', 'percentage', 'dollar', 'amount', 'count', 'total'],
            'technology': ['software', 'hardware', 'api', 'system', 'platform', 'database', 'algorithm'],
            'concept': ['idea', 'concept', 'theory', 'principle', 'method', 'approach', 'strategy']
        }
    
    def extract_additional_features(self, text: str) -> np.ndarray:
        """
        Extract additional semantic features beyond TF-IDF.
        """
        text_lower = text.lower()
        words = text_lower.split()
        
        features = []
        
        # Entity density features
        for entity_type, keywords in self.entity_keywords.items():
            count = sum(1 for word in words if word in keywords)
            density = count / max(len(words), 1)
            features.append(density)
        
        # Text structure features
        features.append(len(words) / 1000)  # Word count normalized
        features.append(sum(1 for c in text if c == '.') / max(len(text), 1))  # Sentence density
        features.append(sum(1 for c in text if c.isupper()) / max(len(text), 1))  # Capitalization
        features.append(sum(1 for w in words if w.endswith('ing')) / max(len(words), 1))  # Verb density
        features.append(sum(1 for w in words if len(w) > 8) / max(len(words), 1))  # Complex word ratio
        
        # Question detection
        features.append(1.0 if '?' in text else 0.0)
        
        # List detection
        features.append(1.0 if '\n' in text and any(c.isdigit() for c in text) else 0.0)
        
        return np.array(features)
    
    def extract_all_features(self, text: str, fit: bool = False) -> np.ndarray:
        """
        Extract combined TF-IDF and semantic features.
        """
        # TF-IDF features
        if fit:
            tfidf_features = self.fit_transform([text])[0]
        else:
            tfidf_features = self.transform_single(text)
        
        # Additional semantic features
        semantic_features = self.extract_additional_features(text)
        
        # Combine
        return np.concatenate([tfidf_features, semantic_features])


class AdaptiveFeatureExtractor(SemanticFeatureExtractor):
    """
    Feature extractor that adapts and evolves with new data.
    """
    
    def __init__(self, max_features: int = 1000):
        super().__init__(max_features)
        self.seen_documents = []
        self.feature_history = []
    
    def update_vocabulary(self, new_documents: List[str]):
        """
        Update vocabulary with new documents (incremental learning).
        """
        self.seen_documents.extend(new_documents)
        
        # Re-fit on all documents to capture new terms
        if len(self.seen_documents) >= 10:  # Update after every 10 new docs
            all_texts = [d['text'] if isinstance(d, dict) else d for d in self.seen_documents]
            
            # Keep existing vocabulary but add new terms
            old_vocab = self.vocabulary_.copy() if self.vocabulary_ else {}
            
            self.fit(all_texts)
            
            # Merge with old vocabulary
            if old_vocab:
                for term, idx in old_vocab.items():
                    if term not in self.vocabulary_:
                        self.vocabulary_[term] = len(self.vocabulary_)
            
            self.seen_documents = []  # Reset buffer
            print(f"Updated vocabulary: {len(self.vocabulary_)} features")


class CategoryFeatureExtractor:
    """
    Manages feature extraction per category.
    """
    
    def __init__(self, max_features: int = 1000):
        self.max_features = max_features
        self.extractors: Dict[str, AdaptiveFeatureExtractor] = {}
    
    def get_extractor(self, category: str) -> AdaptiveFeatureExtractor:
        """Get or create extractor for a category."""
        if category not in self.extractors:
            self.extractors[category] = AdaptiveFeatureExtractor(self.max_features)
        return self.extractors[category]
    
    def extract_for_category(self, text: str, category: str, 
                             fit: bool = False) -> np.ndarray:
        """Extract features for a specific category."""
        extractor = self.get_extractor(category)
        return extractor.extract_all_features(text, fit=fit)
    
    def train_on_category(self, documents: List[str], category: str):
        """Train extractor on category documents."""
        extractor = self.get_extractor(category)
        extractor.fit(documents)
