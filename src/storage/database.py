"""
SQLite Database for storing knowledge base - domain/category wise.
"""

import sqlite3
import json
import os
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime


class KnowledgeDatabase:
    """
    SQLite-based knowledge database with domain/category organization.
    Stores documents, embeddings, and metadata.
    """
    
    def __init__(self, db_path: str = "knowledge.db"):
        self.db_path = db_path
        self.conn = None
        self._init_database()
    
    def _init_database(self):
        """Initialize database schema."""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        
        cursor = self.conn.cursor()
        
        # Domains table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS domains (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Categories table (belongs to domain)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                keywords TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (domain_id) REFERENCES domains(id),
                UNIQUE(domain_id, name)
            )
        """)
        
        # Documents table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE NOT NULL,
                title TEXT,
                content TEXT NOT NULL,
                summary TEXT,
                domain_id INTEGER NOT NULL,
                category_id INTEGER NOT NULL,
                embedding BLOB,
                tfidf_features BLOB,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_accessed TIMESTAMP,
                access_count INTEGER DEFAULT 0,
                relevance_score REAL DEFAULT 0.5,
                is_learned INTEGER DEFAULT 0,
                FOREIGN KEY (domain_id) REFERENCES domains(id),
                FOREIGN KEY (category_id) REFERENCES categories(id)
            )
        """)
        
        # Queries/Questions log (for learning from user interactions)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS query_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                domain_id INTEGER,
                category_id INTEGER,
                relevant_doc_ids TEXT,
                user_feedback INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (domain_id) REFERENCES domains(id),
                FOREIGN KEY (category_id) REFERENCES categories(id)
            )
        """)
        
        # Training data for neural networks
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS training_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain_id INTEGER NOT NULL,
                category_id INTEGER NOT NULL,
                features BLOB NOT NULL,
                label INTEGER NOT NULL,
                source_doc_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (domain_id) REFERENCES domains(id),
                FOREIGN KEY (category_id) REFERENCES categories(id),
                FOREIGN KEY (source_doc_id) REFERENCES documents(id)
            )
        """)
        
        # Create indexes for faster queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_domain ON documents(domain_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_category ON documents(category_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_url ON documents(url)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_categories_domain ON categories(domain_id)")
        
        self.conn.commit()
        
        print(f"Database initialized at: {self.db_path}")
    
    # Domain operations
    def add_domain(self, name: str, description: str = None) -> int:
        """Add a new domain."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO domains (name, description) VALUES (?, ?)",
                (name, description)
            )
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # Domain already exists, get its ID
            cursor.execute("SELECT id FROM domains WHERE name = ?", (name,))
            return cursor.fetchone()[0]
    
    def get_domain(self, name: str) -> Optional[Dict]:
        """Get domain by name."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM domains WHERE name = ?", (name,))
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def list_domains(self) -> List[Dict]:
        """List all domains."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM domains ORDER BY name")
        return [dict(row) for row in cursor.fetchall()]
    
    # Category operations
    def add_category(self, domain_name: str, name: str, 
                     description: str = None, keywords: List[str] = None) -> int:
        """Add a new category to a domain."""
        domain = self.get_domain(domain_name)
        if not domain:
            domain_id = self.add_domain(domain_name)
        else:
            domain_id = domain['id']
        
        cursor = self.conn.cursor()
        keywords_str = json.dumps(keywords) if keywords else None
        
        try:
            cursor.execute(
                """INSERT INTO categories (domain_id, name, description, keywords) 
                   VALUES (?, ?, ?, ?)""",
                (domain_id, name, description, keywords_str)
            )
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            cursor.execute(
                "SELECT id FROM categories WHERE domain_id = ? AND name = ?",
                (domain_id, name)
            )
            return cursor.fetchone()[0]
    
    def get_category(self, domain_name: str, category_name: str) -> Optional[Dict]:
        """Get category by domain and name."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT c.* FROM categories c
            JOIN domains d ON c.domain_id = d.id
            WHERE d.name = ? AND c.name = ?
        """, (domain_name, category_name))
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def list_categories(self, domain_name: str) -> List[Dict]:
        """List all categories in a domain."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT c.* FROM categories c
            JOIN domains d ON c.domain_id = d.id
            WHERE d.name = ?
            ORDER BY c.name
        """, (domain_name,))
        return [dict(row) for row in cursor.fetchall()]
    
    # Document operations
    def add_document(self, url: str, title: str, content: str,
                     domain_name: str, category_name: str,
                     summary: str = None, embedding: np.ndarray = None,
                     tfidf_features: np.ndarray = None) -> int:
        """Add a new document."""
        domain = self.get_domain(domain_name)
        if not domain:
            domain_id = self.add_domain(domain_name)
            domain = self.get_domain(domain_name)
        else:
            domain_id = domain['id']
        
        category = self.get_category(domain_name, category_name)
        if not category:
            category_id = self.add_category(domain_name, category_name)
            category = self.get_category(domain_name, category_name)
        else:
            category_id = category['id']
        
        cursor = self.conn.cursor()
        
        # Convert numpy arrays to bytes
        embedding_blob = embedding.tobytes() if embedding is not None else None
        tfidf_blob = tfidf_features.tobytes() if tfidf_features is not None else None
        
        try:
            cursor.execute("""
                INSERT INTO documents 
                (url, title, content, summary, domain_id, category_id, embedding, tfidf_features)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (url, title, content, summary, domain_id, category_id, embedding_blob, tfidf_blob))
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # Update existing document
            cursor.execute("""
                UPDATE documents SET title = ?, content = ?, summary = ?,
                embedding = ?, tfidf_features = ?, fetched_at = CURRENT_TIMESTAMP
                WHERE url = ?
            """, (title, content, summary, embedding_blob, tfidf_blob, url))
            self.conn.commit()
            cursor.execute("SELECT id FROM documents WHERE url = ?", (url,))
            return cursor.fetchone()[0]
    
    def get_document(self, doc_id: int) -> Optional[Dict]:
        """Get document by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
        row = cursor.fetchone()
        if row:
            doc = dict(row)
            # Decode blob fields
            if doc.get('embedding'):
                doc['embedding'] = np.frombuffer(doc['embedding'], dtype=np.float64)
            if doc.get('tfidf_features'):
                doc['tfidf_features'] = np.frombuffer(doc['tfidf_features'], dtype=np.float64)
            return doc
        return None
    
    def get_documents_by_category(self, domain_name: str, category_name: str) -> List[Dict]:
        """Get all documents in a category."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT d.* FROM documents d
            JOIN categories c ON d.category_id = c.id
            JOIN domains dom ON d.domain_id = dom.id
            WHERE dom.name = ? AND c.name = ?
            ORDER BY d.relevance_score DESC
        """, (domain_name, category_name))
        
        docs = []
        for row in cursor.fetchall():
            doc = dict(row)
            if doc.get('embedding'):
                doc['embedding'] = np.frombuffer(doc['embedding'], dtype=np.float64)
            if doc.get('tfidf_features'):
                doc['tfidf_features'] = np.frombuffer(doc['tfidf_features'], dtype=np.float64)
            docs.append(doc)
        return docs
    
    def get_all_documents(self, domain_name: str = None) -> List[Dict]:
        """Get all documents, optionally filtered by domain."""
        cursor = self.conn.cursor()
        
        if domain_name:
            cursor.execute("""
                SELECT d.* FROM documents d
                JOIN domains dom ON d.domain_id = dom.id
                WHERE dom.name = ?
                ORDER BY d.relevance_score DESC
            """, (domain_name,))
        else:
            cursor.execute("SELECT * FROM documents ORDER BY relevance_score DESC")
        
        docs = []
        for row in cursor.fetchall():
            doc = dict(row)
            if doc.get('embedding'):
                doc['embedding'] = np.frombuffer(doc['embedding'], dtype=np.float64)
            if doc.get('tfidf_features'):
                doc['tfidf_features'] = np.frombuffer(doc['tfidf_features'], dtype=np.float64)
            docs.append(doc)
        return docs
    
    def update_document_relevance(self, doc_id: int, score: float):
        """Update document relevance score (for learning)."""
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE documents SET relevance_score = ? WHERE id = ?",
            (score, doc_id)
        )
        self.conn.commit()
    
    def mark_document_learned(self, doc_id: int):
        """Mark document as learned by neural network."""
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE documents SET is_learned = 1 WHERE id = ?",
            (doc_id,)
        )
        self.conn.commit()
    
    def get_tfidf_features(self, domain_name: str, category_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get all TF-IDF features and labels for training.
        Returns (features, labels) arrays.
        """
        docs = self.get_documents_by_category(domain_name, category_name)
        
        features = []
        labels = []
        
        for doc in docs:
            if doc.get('tfidf_features') is not None:
                features.append(doc['tfidf_features'])
                labels.append(1 if doc['relevance_score'] > 0.5 else 0)
        
        if not features:
            return np.array([]), np.array([])
        
        return np.array(features), np.array(labels)
    
    def log_query(self, query_text: str, domain_name: str = None,
                  category_name: str = None, relevant_doc_ids: List[int] = None,
                  user_feedback: int = None):
        """Log a query for learning."""
        domain_id = None
        category_id = None
        
        if domain_name:
            domain = self.get_domain(domain_name)
            if domain:
                domain_id = domain['id']
        
        if category_name and domain_name:
            category = self.get_category(domain_name, category_name)
            if category:
                category_id = category['id']
        
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO query_log (query_text, domain_id, category_id, relevant_doc_ids, user_feedback)
            VALUES (?, ?, ?, ?, ?)
        """, (query_text, domain_id, category_id, 
              json.dumps(relevant_doc_ids) if relevant_doc_ids else None,
              user_feedback))
        self.conn.commit()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        cursor = self.conn.cursor()
        
        stats = {}
        
        # Count domains
        cursor.execute("SELECT COUNT(*) FROM domains")
        stats['domains'] = cursor.fetchone()[0]
        
        # Count categories
        cursor.execute("SELECT COUNT(*) FROM categories")
        stats['categories'] = cursor.fetchone()[0]
        
        # Count documents
        cursor.execute("SELECT COUNT(*) FROM documents")
        stats['documents'] = cursor.fetchone()[0]
        
        # Count learned documents
        cursor.execute("SELECT COUNT(*) FROM documents WHERE is_learned = 1")
        stats['learned_documents'] = cursor.fetchone()[0]
        
        # Count queries
        cursor.execute("SELECT COUNT(*) FROM query_log")
        stats['queries'] = cursor.fetchone()[0]
        
        # Documents per domain
        cursor.execute("""
            SELECT d.name, COUNT(doc.id) as count 
            FROM domains d 
            LEFT JOIN documents doc ON d.id = doc.domain_id 
            GROUP BY d.name
        """)
        stats['documents_per_domain'] = {row[0]: row[1] for row in cursor.fetchall()}
        
        return stats
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
