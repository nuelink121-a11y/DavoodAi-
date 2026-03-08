# 🤖 Self-Learning AI Brain

A **zero-cost, self-learning AI system** that learns from web documents using custom neural networks. No external APIs, no cloud services — everything runs locally!

## ✨ Features

- 🌐 **Web Document Ingestion** - Fetch and parse articles, news, and documents from any URL
- 🧠 **Custom Neural Networks** - Each domain/category has its own trained NN
- 📊 **TF-IDF Feature Extraction** - Uses scikit-learn for feature extraction
- 🗄️ **SQLite Database** - All data stored in `.db` files, organized by domain/category
- 🔄 **Self-Evolving** - Learns from each query and user feedback
- 💯 **100% Free** - No paid APIs, no subscriptions

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Ingest Your First Document

```bash
python main.py ingest "https://example.com/article" -d technology -c AI
```

### 3. Ask Questions

```bash
python main.py query "What is artificial intelligence?" -d technology -c AI
```

### 4. Check Stats

```bash
python main.py stats
```

## 📖 Usage Examples

### Ingest Multiple URLs

Create a file `urls.txt`:
```
https://example.com/article1
https://example.com/article2
https://example.com/article3
```

Then run:
```bash
python main.py ingest-many urls.txt -d technology -c AI
```

### Interactive Mode

```bash
python main.py interactive
```

## 🏗️ Architecture

```

                    SelfLearningBrain                     │

  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
  │ Web      │  │ Document │  │ Feature  │              │
  │ Fetcher  │→ │ Chunker  │→ │ Extractor│              │
  └──────────┘  └──────────┘  └──────────┘              │
       ↓                                    ↓            │
  ┌─────────────────────────────────────────────┐       │
  │              SQLite Database (.db)           │       │
  │  ┌─────────┐  ┌─────────┐  ┌─────────┐     │       │
  │  │ Domain1 │  │ Domain2 │  │ Domain3 │     │       │
  │  │ ┌─────┐ │  │ ┌─────┐ │  │ ┌─────┐ │     │       │
  │  │ │ Cat1│ │  │ │ Cat1│ │  │ │ Cat1│ │     │       │
  │  │ │ Docs│ │  │ │ Docs│ │  │ │ Docs│ │     │       │
  │  │ │ NN  │ │  │ │ NN  │ │  │ │ NN  │ │     │       │
  │  │ └─────┘ │  │ └─────┘ │  │ └─────┘ │     │       │
  │  └─────────┘  └─────────┘  └─────────┘     │       │
  └─────────────────────────────────────────────┘       │
                           ↓                              │
  ┌─────────────────────────────────────────────┐       │
  │     Neural Network Training & Prediction     │       │
  └─────────────────────────────────────────────┘       │

```

## 📁 Project Structure

```
 main.py                 # CLI interface
 requirements.txt        # Dependencies
 knowledge.db           # SQLite database (created on first run)
 models/                # Neural network weights (per domain/category)
   └── domain/
       └── category_network.json
 src/
    ├── brain.py           # Main AI Brain
    ├── fetcher/           # Web fetching
    ├── processor/         # Text chunking & features
    ├── neural/            # Neural network implementation
    └── storage/           # Database management
```

## 🔧 Commands

| Command | Description |
|---------|-------------|
| `ingest <url>` | Add a web document |
| `ingest-many <file>` | Add multiple URLs from file |
| `query <question>` | Ask a question |
| `train` | Train neural network |
| `stats` | Show system statistics |
| `domains` | List all domains |
| `interactive` | Interactive mode |

## 🧠 How It Works

1. **Ingestion**: Fetches web content, extracts text, creates TF-IDF features
2. **Storage**: Saves to SQLite with domain/category organization
3. **Training**: Trains a neural network per category using TF-IDF vectors
4. **Query**: Finds relevant documents using NN + cosine similarity
5. **Learning**: Updates NN weights based on user feedback

## 🎓 Self-Learning

The AI learns in multiple ways:
- **Document ingestion** → Trains on new content
- **Query feedback** → Updates relevance scores
- **User signals** → Incremental NN training

The more you use it, the smarter it gets!

## 📝 License

MIT License - Free forever!
