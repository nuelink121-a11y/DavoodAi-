"""
Web Fetcher - Fetch and parse web documents, articles, and news.
"""

import requests
from bs4 import BeautifulSoup
import re
import time
from typing import Dict, Optional, List
from urllib.parse import urlparse, urljoin
from datetime import datetime


class WebFetcher:
    """
    Fetches and parses web content from URLs.
    Extracts title, content, and metadata from web pages.
    """
    
    def __init__(self, timeout: int = 30, max_content_length: int = 50000,
                 user_agent: str = None):
        self.timeout = timeout
        self.max_content_length = max_content_length
        
        self.headers = {
            'User-Agent': user_agent or 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
    
    def fetch(self, url: str) -> Optional[Dict]:
        """
        Fetch content from a URL.
        Returns dict with title, content, summary, and metadata.
        """
        try:
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Extract content
            title = self._extract_title(soup)
            content = self._extract_content(soup, url)
            summary = self._generate_summary(content)
            metadata = self._extract_metadata(soup, url)
            
            # Truncate content if too long
            if len(content) > self.max_content_length:
                content = content[:self.max_content_length] + "..."
            
            return {
                'url': url,
                'title': title,
                'content': content,
                'summary': summary,
                'fetched_at': datetime.now().isoformat(),
                'metadata': metadata,
                'domain': urlparse(url).netloc,
                'status': 'success'
            }
            
        except requests.RequestException as e:
            return {
                'url': url,
                'status': 'error',
                'error': str(e)
            }
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        # Try multiple methods
        if soup.title:
            return soup.title.string.strip()
        
        h1 = soup.find('h1')
        if h1:
            return h1.get_text().strip()
        
        og_title = soup.find('meta', property='og:title')
        if og_title and og_title.get('content'):
            return og_title['content'].strip()
        
        return "Untitled"
    
    def _extract_content(self, soup: BeautifulSoup, url: str) -> str:
        """Extract main content from the page."""
        # Remove scripts, styles, nav, footer, etc.
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 
                        'aside', 'form', 'iframe', 'noscript']):
            tag.decompose()
        
        # Try to find main content areas
        content = ""
        
        # Method 1: Look for article tag
        article = soup.find('article')
        if article:
            content = article.get_text(separator='\n', strip=True)
        
        # Method 2: Look for main tag
        if not content:
            main = soup.find('main')
            if main:
                content = main.get_text(separator='\n', strip=True)
        
        # Method 3: Look for common content class names
        if not content:
            for class_name in ['content', 'article-content', 'post-content', 
                              'entry-content', 'story-body', 'main-content']:
                elem = soup.find(class_=class_name)
                if elem:
                    content = elem.get_text(separator='\n', strip=True)
                    break
        
        # Method 4: Find the largest text block
        if not content:
            paragraphs = soup.find_all('p')
            if paragraphs:
                content = '\n\n'.join([p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)])
        
        # Method 5: Fallback to body text
        if not content:
            body = soup.find('body')
            if body:
                content = body.get_text(separator='\n', strip=True)
        
        # Clean up whitespace
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r' {2,}', ' ', content)
        
        return content.strip()
    
    def _generate_summary(self, content: str, max_length: int = 300) -> str:
        """Generate a summary from content."""
        if not content:
            return ""
        
        # Take first few sentences
        sentences = re.split(r'[.!?]+', content)
        summary = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(summary) + len(sentence) <= max_length:
                summary += sentence + ". "
            else:
                break
        
        return summary.strip()
    
    def _extract_metadata(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract metadata from the page."""
        metadata = {
            'description': None,
            'keywords': None,
            'author': None,
            'published_date': None,
            'language': None
        }
        
        # Description
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if not meta_desc:
            meta_desc = soup.find('meta', property='og:description')
        if meta_desc and meta_desc.get('content'):
            metadata['description'] = meta_desc['content'].strip()
        
        # Keywords
        meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
        if meta_keywords and meta_keywords.get('content'):
            metadata['keywords'] = meta_keywords['content'].strip()
        
        # Author
        meta_author = soup.find('meta', attrs={'name': 'author'})
        if not meta_author:
            meta_author = soup.find('meta', property='article:author')
        if meta_author and meta_author.get('content'):
            metadata['author'] = meta_author['content'].strip()
        
        # Published date
        meta_date = soup.find('meta', property='article:published_time')
        if not meta_date:
            meta_date = soup.find('meta', attrs={'name': 'date'})
        if meta_date and meta_date.get('content'):
            metadata['published_date'] = meta_date['content'].strip()
        
        # Language
        html_tag = soup.find('html')
        if html_tag and html_tag.get('lang'):
            metadata['language'] = html_tag['lang']
        
        return metadata
    
    def fetch_multiple(self, urls: List[str], delay: float = 1.0) -> List[Dict]:
        """
        Fetch multiple URLs with delay between requests.
        """
        results = []
        
        for url in urls:
            print(f"Fetching: {url}")
            result = self.fetch(url)
            results.append(result)
            
            # Respectful delay between requests
            if delay > 0 and url != urls[-1]:
                time.sleep(delay)
        
        return results
    
    def discover_links(self, url: str, max_links: int = 20) -> List[str]:
        """
        Discover links on a page (for crawling).
        """
        try:
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'lxml')
            base_url = urlparse(url)
            
            links = []
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                
                # Skip empty or javascript links
                if not href or href.startswith('javascript:') or href.startswith('#'):
                    continue
                
                # Make absolute URL
                absolute_url = urljoin(url, href)
                
                # Only keep same-domain links
                if urlparse(absolute_url).netloc == base_url.netloc:
                    links.append(absolute_url)
                
                if len(links) >= max_links:
                    break
            
            return links
            
        except requests.RequestException:
            return []
    
    def detect_content_type(self, url: str) -> str:
        """Detect what type of content the URL points to."""
        url_lower = url.lower()
        
        if any(word in url_lower for word in ['blog', 'article', 'post', 'news']):
            return 'article'
        elif any(word in url_lower for word in ['product', 'shop', 'store']):
            return 'product'
        elif any(word in url_lower for word in ['docs', 'documentation', 'wiki']):
            return 'documentation'
        elif any(word in url_lower for word in ['forum', 'discussion', 'community']):
            return 'forum'
        else:
            return 'general'
