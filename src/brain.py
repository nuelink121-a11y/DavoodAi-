"""
Self-Learning AI Brain - Main orchestrator for the AI system.
Learns from web documents, trains neural networks per domain/category,
and provides intelligent question answering.
"""

import numpy as np
import os
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from .fetcher.web_fetcher import WebFetcher
from .processor.chunker import TextChunker
from .processor.feature_extractor import SemanticFeatureExtractor, CategoryFeatureExtractor
from .storage.database import KnowledgeDatabase
from .neural.network import NeuralNetwork
from .neural.trainer import NetworkTrainer


class SelfLearningBrain:
    """
    Main AI Brain that orchestrates all components.
    - Fetches web documents
    - Processes and extracts features
    - Stores in SQLite database
    - Trains neural networks per domain/category
    - Answers questions using learned knowledge
    """
    
    def __init__(self, db_path: str = "knowledge.db", models_dir: str = "models",
                 max_features: int = 1000, chunk_size: int = 500):
        self.db_path = db_path
        self.models_dir = models_dir
        self.max_features = max_features
        
        # Initialize components
        print("Initializing AI Brain...")
        
        self.fetcher = WebFetcher()
        self.chunker = TextChunker(chunk_size=chunk_size)
        self.database = KnowledgeDatabase(db_path)
        self.trainer = NetworkTrainer(models_dir)
        self.feature_extractor = CategoryFeatureExtractor(max_features)
        
        # State
        self.is_ready = False
        self.current_domain = None
        self.current_category = None
        
        os.makedirs(models_dir, exist_ok=True)
        
        print("✓ AI Brain initialized!")
        print(f"  Database: {db_path}")
        print(f"  Models: {models_dir}")
    
    def ingest_url(self, url: str, domain: str, category: str, 
                   auto_train: bool = True) -> Dict:
        """
        Fetch and ingest a URL into the knowledge base.
        
        Args:
            url: The URL to fetch
            domain: Domain name (e.g., 'technology', 'health')
            category: Category within domain (e.g., 'AI', 'medicine')
            auto_train: Whether to auto-train after ingestion
            
        Returns:
            Status dictionary
        """
        print(f"\n📥 Ingesting: {url}")
        print(f"   Domain: {domain} | Category: {category}")
        
        # Fetch content
        result = self.fetcher.fetch(url)
        
        if result.get('status') != 'success':
            return {
                'success': False,
                'error': result.get('error', 'Failed to fetch'),
                'url': url
            }
        
        # Extract content
        title = result.get('title', 'Untitled')
        content = result.get('content', '')
        summary = result.get('summary', '')
        
        if not content:
            return {
                'success': False,
                'error': 'No content extracted',
                'url': url
            }
        
        # Extract features
        features = self.feature_extractor.extract_for_category(
            content, f"{domain}:{category}", fit=True
        )
        
        # Store in database
        doc_id = self.database.add_document(
            url=url,
            title=title,
            content=content,
            domain_name=domain,
            category_name=category,
            summary=summary,
            tfidf_features=features
        )
        
        print(f"✓ Document stored (ID: {doc_id})")
        
        # Auto-train neural network if enabled
        if auto_train:
            self.train_on_category(domain, category)
        
        return {
            'success': True,
            'doc_id': doc_id,
            'title': title,
            'domain': domain,
            'category': category,
            'content_length': len(content),
            'feature_dim': len(features)
        }
    
    def ingest_urls(self, urls: List[str], domain: str, category: str,
                    delay: float = 1.0) -> Dict:
        """
        Ingest multiple URLs.
        """
        results = []
        
        for i, url in enumerate(urls):
            print(f"\n[{i+1}/{len(urls)}] Processing: {url}")
            
            result = self.ingest_url(url, domain, category, auto_train=False)
            results.append(result)
            
            # Delay between requests
            if delay > 0 and i < len(urls) - 1:
                import time
                time.sleep(delay)
        
        # Train after all ingested
        print("\n🧠 Training neural network on all documents...")
        self.train_on_category(domain, category)
        
        successful = sum(1 for r in results if r.get('success'))
        
        return {
            'total': len(urls),
            'successful': successful,
            'failed': len(urls) - successful,
            'results': results
        }
    
    def train_on_category(self, domain: str, category: str, 
                          epochs: int = 100) -> Dict:
        """
        Train neural network for a specific domain/category.
        """
        print(f"\n🧠 Training neural network for {domain}/{category}...")
        
        # Get all documents in category
        docs = self.database.get_documents_by_category(domain, category)
        
        if not docs:
            return {
                'success': False,
                'error': 'No documents found in category'
            }
        
        # Prepare training data
        features = []
        labels = []
        
        for doc in docs:
            if doc.get('tfidf_features') is not None:
                features.append(doc['tfidf_features'])
                # Use relevance score as label
                labels.append(1 if doc.get('relevance_score', 0.5) > 0.3 else 0)
        
        if not features:
            return {
                'success': False,
                'error': 'No feature data available for training'
            }
        
        X = np.array(features)
        y = np.array(labels)
        
        # Ensure we have enough samples
        if len(X) < 2:
            # Create synthetic training data
            X = np.vstack([X, X + np.random.randn(*X.shape) * 0.1])
            y = np.array([y[0], y[0]])
        
        print(f"   Training on {len(X)} samples...")
        
        # Train network
        result = self.trainer.train_on_documents(
            domain=domain,
            category=category,
            features=X,
            labels=y,
            epochs=epochs
        )
        
        # Mark documents as learned
        for doc in docs:
            self.database.mark_document_learned(doc['id'])
        
        print(f"✓ Training complete! Loss: {result.get('final_loss', 'N/A'):.4f}")
        
        return {
            'success': True,
            'domain': domain,
            'category': category,
            'samples_trained': len(X),
            'final_loss': result.get('final_loss'),
            'final_accuracy': result.get('final_accuracy')
        }
    
    def query(self, question: str, domain: str = None, 
              category: str = None, top_k: int = 5) -> Dict:
        """
        Query the knowledge base and get intelligent answer.
        
        Args:
            question: The question to answer
            domain: Optional domain to search in
            category: Optional category to search in
            top_k: Number of relevant documents to retrieve
            
        Returns:
            Answer dictionary with relevant documents and insights
        """
        print(f"\n🔍 Query: {question}")
        
        # Extract features from question
        query_key = f"{domain or 'general'}:{category or 'general'}"
        query_features = self.feature_extractor.extract_for_category(
            question, query_key
        )
        
        # Get relevant documents
        if domain and category:
            docs = self.database.get_documents_by_category(domain, category)
        elif domain:
            docs = self.database.get_all_documents(domain)
        else:
            docs = self.database.get_all_documents()
        
        if not docs:
            return {
                'success': False,
                'error': 'No documents found',
                'question': question
            }
        
        # Calculate similarity scores
        similarities = []
        for doc in docs:
            if doc.get('tfidf_features') is not None:
                # Use neural network if available
                try:
                    scores = self.trainer.predict_relevance(
                        domain or 'general',
                        category or 'general',
                        doc['tfidf_features'].reshape(1, -1)
                    )
                    nn_score = scores[0] if len(scores) > 0 else 0.5
                except:
                    nn_score = 0.5
                
                # Fallback to cosine similarity
                tfidf_sim = self._cosine_similarity(
                    query_features, doc['tfidf_features']
                )
                
                # Combine scores
                combined_score = 0.6 * tfidf_sim + 0.4 * nn_score
                
                similarities.append({
                    'doc': doc,
                    'score': combined_score,
                    'tfidf_score': tfidf_sim,
                    'nn_score': nn_score
                })
        
        # Sort by score
        similarities.sort(key=lambda x: x['score'], reverse=True)
        
        # Get top K
        top_docs = similarities[:top_k]
        
        if not top_docs:
            return {
                'success': False,
                'error': 'No relevant documents found',
                'question': question
            }
        
        # Generate answer from top documents
        answer_context = self._build_answer_context(top_docs)
        answer = self._generate_answer(question, answer_context)
        
        # Log query for learning
        self.database.log_query(
            question,
            domain,
            category,
            [d['doc']['id'] for d in top_docs]
        )
        
        return {
            'success': True,
            'question': question,
            'answer': answer,
            'relevant_documents': [
                {
                    'title': d['doc'].get('title', 'Untitled'),
                    'url': d['doc'].get('url', ''),
                    'score': d['score'],
                    'summary': d['doc'].get('summary', '')[:200]
                }
                for d in top_docs
            ],
            'domain': domain,
            'category': category
        }
    
    def learn_from_feedback(self, query: str, helpful: bool, 
                            domain: str = None, category: str = None):
        """
        Learn from user feedback to improve future answers.
        """
        print(f"\n📚 Learning from feedback: {'helpful' if helpful else 'not helpful'}")
        
        # Get documents for this query
        docs = self.database.get_documents_by_category(
            domain or 'general', 
            category or 'general'
        )
        
        if not docs:
            return
        
        # Extract features
        query_key = f"{domain or 'general'}:{category or 'general'}"
        query_features = self.feature_extractor.extract_for_category(query, query_key)
        
        # Update relevance scores based on feedback
        for doc in docs:
            if doc.get('tfidf_features') is not None:
                sim = self._cosine_similarity(query_features, doc['tfidf_features'])
                
                # Increase or decrease relevance based on feedback
                current_score = doc.get('relevance_score', 0.5)
                if helpful:
                    new_score = min(1.0, current_score + sim * 0.1)
                else:
                    new_score = max(0.0, current_score - sim * 0.1)
                
                self.database.update_document_relevance(doc['id'], new_score)
        
        # Incremental training
        if domain and category:
            try:
                self.trainer.incremental_train(
                    domain, category,
                    query_features.reshape(1, -1),
                    np.array([1 if helpful else 0]),
                    epochs=10
                )
            except:
                pass
    
    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot / (norm1 * norm2))
    
    def _build_answer_context(self, top_docs: List[Dict]) -> str:
        """Build context from top documents for answer generation."""
        context_parts = []
        
        for i, d in enumerate(top_docs, 1):
            doc = d['doc']
            content = doc.get('content', '')
            
            # Get relevant excerpt
            excerpt = content[:500] + "..." if len(content) > 500 else content
            context_parts.append(
                f"[{i}] {doc.get('title', 'Untitled')}\n{excerpt}\n"
            )
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, question: str, context: str) -> str:
        """
        Generate answer from retrieved context.
        Uses extractive approach - finds most relevant sentences.
        """
        # Simple extractive QA - find sentences containing question keywords
        question_words = set(question.lower().split())
        
        sentences = context.split('. ')
        relevant_sentences = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Score sentence by keyword overlap
            words_in_sentence = set(sentence_lower.split())
            overlap = len(question_words & words_in_sentence)
            
            if overlap > 0:
                relevant_sentences.append((sentence, overlap))
        
        # Sort by relevance
        relevant_sentences.sort(key=lambda x: x[1], reverse=True)
        
        if relevant_sentences:
            # Build answer from top sentences
            answer_parts = []
            for sentence, score in relevant_sentences[:3]:
                answer_parts.append(sentence.strip())
            
            answer = '. '.join(answer_parts)
            
            # Clean up
            if not answer.endswith('.'):
                answer += '.'
            
            return answer
        else:
            # Fallback - use first part of context
            return context[:500] + "..." if len(context) > 500 else context
    
    def get_stats(self) -> Dict:
        """Get system statistics."""
        return self.database.get_stats()
    
    def list_domains(self) -> List[Dict]:
        """List all domains."""
        return self.database.list_domains()
    
    def list_categories(self, domain: str) -> List[Dict]:
        """List categories in a domain."""
        return self.database.list_categories(domain)
    
    def close(self):
        """Clean up resources."""
        self.database.close()
        print("✓ AI Brain closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
