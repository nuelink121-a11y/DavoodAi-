#!/usr/bin/env python3
"""
Self-Learning AI Brain - Command Line Interface
Zero-cost, local, neural network powered AI system.
"""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.brain import SelfLearningBrain


def main():
    parser = argparse.ArgumentParser(
        description='Self-Learning AI Brain - Learn from web documents'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest a URL')
    ingest_parser.add_argument('url', help='URL to ingest')
    ingest_parser.add_argument('--domain', '-d', required=True, help='Domain name')
    ingest_parser.add_argument('--category', '-c', required=True, help='Category name')
    ingest_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # Ingest-multiple command
    ingest_multi_parser = subparsers.add_parser('ingest-many', help='Ingest multiple URLs')
    ingest_multi_parser.add_argument('file', help='File with URLs (one per line)')
    ingest_multi_parser.add_argument('--domain', '-d', required=True, help='Domain name')
    ingest_multi_parser.add_argument('--category', '-c', required=True, help='Category name')
    ingest_multi_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Ask a question')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--domain', '-d', help='Domain to search in')
    query_parser.add_argument('--category', '-c', help='Category to search in')
    query_parser.add_argument('--top-k', '-k', type=int, default=5, help='Number of results')
    query_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train neural network')
    train_parser.add_argument('--domain', '-d', required=True, help='Domain name')
    train_parser.add_argument('--category', '-c', required=True, help='Category name')
    train_parser.add_argument('--epochs', '-e', type=int, default=100, help='Training epochs')
    train_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    stats_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # List domains
    list_parser = subparsers.add_parser('domains', help='List all domains')
    list_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    # Interactive mode
    interact_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    interact_parser.add_argument('--db', default='knowledge.db', help='Database path')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize brain
    brain = None
    
    try:
        if args.command == 'ingest':
            brain = SelfLearningBrain(db_path=args.db)
            result = brain.ingest_url(args.url, args.domain, args.category)
            
            if result.get('success'):
                print(f"\n✓ Successfully ingested!")
                print(f"  Title: {result.get('title')}")
                print(f"  Domain: {result.get('domain')}")
                print(f"  Category: {result.get('category')}")
                print(f"  Content length: {result.get('content_length')} chars")
            else:
                print(f"\n✗ Error: {result.get('error')}")
        
        elif args.command == 'ingest-many':
            # Read URLs from file
            with open(args.file, 'r') as f:
                urls = [line.strip() for line in f if line.strip() and not line.startswith('#')]
            
            brain = SelfLearningBrain(db_path=args.db)
            result = brain.ingest_urls(urls, args.domain, args.category)
            
            print(f"\n✓ Ingestion complete!")
            print(f"  Total: {result.get('total')}")
            print(f"  Successful: {result.get('successful')}")
            print(f"  Failed: {result.get('failed')}")
        
        elif args.command == 'query':
            brain = SelfLearningBrain(db_path=args.db)
            result = brain.query(
                args.question, 
                domain=args.domain, 
                category=args.category,
                top_k=args.top_k
            )
            
            if result.get('success'):
                print(f"\n📝 Answer:")
                print("-" * 50)
                print(result.get('answer'))
                print("-" * 50)
                print(f"\n📚 Relevant documents:")
                for i, doc in enumerate(result.get('relevant_documents', []), 1):
                    print(f"  [{i}] {doc.get('title')}")
                    print(f"      Score: {doc.get('score'):.3f}")
                    print(f"      URL: {doc.get('url')}")
            else:
                print(f"\n✗ Error: {result.get('error')}")
        
        elif args.command == 'train':
            brain = SelfLearningBrain(db_path=args.db)
            result = brain.train_on_category(args.domain, args.category, args.epochs)
            
            if result.get('success'):
                print(f"\n✓ Training complete!")
                print(f"  Samples: {result.get('samples_trained')}")
                print(f"  Loss: {result.get('final_loss'):.4f}")
                print(f"  Accuracy: {result.get('final_accuracy'):.4f}")
            else:
                print(f"\n✗ Error: {result.get('error')}")
        
        elif args.command == 'stats':
            brain = SelfLearningBrain(db_path=args.db)
            stats = brain.get_stats()
            
            print("\n📊 System Statistics")
            print("=" * 40)
            print(f"Domains: {stats.get('domains', 0)}")
            print(f"Categories: {stats.get('categories', 0)}")
            print(f"Documents: {stats.get('documents', 0)}")
            print(f"Learned: {stats.get('learned_documents', 0)}")
            print(f"Queries: {stats.get('queries', 0)}")
            print("\nDocuments per domain:")
            for domain, count in stats.get('documents_per_domain', {}).items():
                print(f"  {domain}: {count}")
        
        elif args.command == 'domains':
            brain = SelfLearningBrain(db_path=args.db)
            domains = brain.list_domains()
            
            print("\n📁 Domains")
            print("=" * 40)
            for domain in domains:
                print(f"  • {domain.get('name')}")
                categories = brain.list_categories(domain['name'])
                for cat in categories:
                    print(f"      └─ {cat.get('name')}")
        
        elif args.command == 'interactive':
            brain = SelfLearningBrain(db_path=args.db)
            
            print("\n" + "=" * 50)
            print("🤖 Self-Learning AI Brain - Interactive Mode")
            print("=" * 50)
            print("Commands:")
            print("  ingest <url> <domain> <category> - Add a document")
            print("  query <question>                - Ask a question")
            print("  stats                           - Show statistics")
            print("  domains                         - List domains")
            print("  quit/exit                       - Exit")
            print("=" * 50)
            
            while True:
                try:
                    cmd = input("\n> ").strip()
                    
                    if not cmd:
                        continue
                    
                    parts = cmd.split()
                    
                    if parts[0] in ['quit', 'exit', 'q']:
                        break
                    
                    elif parts[0] == 'ingest' and len(parts) >= 4:
                        _, url, domain, category = parts[0], parts[1], parts[2], parts[3]
                        result = brain.ingest_url(url, domain, category)
                        print(f"✓ Ingested: {result.get('title', 'Unknown')}")
                    
                    elif parts[0] == 'query' and len(parts) > 1:
                        question = ' '.join(parts[1:])
                        result = brain.query(question, top_k=3)
                        if result.get('success'):
                            print(f"\n📝 {result.get('answer')}")
                        else:
                            print(f"✗ {result.get('error')}")
                    
                    elif parts[0] == 'stats':
                        stats = brain.get_stats()
                        print(f"Documents: {stats.get('documents', 0)}")
                        print(f"Learned: {stats.get('learned_documents', 0)}")
                    
                    elif parts[0] == 'domains':
                        domains = brain.list_domains()
                        for d in domains:
                            print(f"  • {d['name']}")
                    
                    else:
                        print("Unknown command. Try: ingest, query, stats, domains")
                
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"Error: {e}")
            
            print("\nGoodbye!")
    
    finally:
        if brain:
            brain.close()


if __name__ == '__main__':
    main()
