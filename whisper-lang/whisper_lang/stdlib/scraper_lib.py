import time
import urllib.request
import urllib.error
from urllib.parse import urljoin
import re
from unittest.mock import patch, MagicMock
import unittest

class PoliteScraper:
    """
    A polite web crawler helper that implements rate-limiting and basic extraction.
    """
    def __init__(self, delay: float = 1.0, user_agent: str = "WhisperBot/1.0"):
        self.delay = delay
        self.headers = {'User-Agent': user_agent}

    def fetch_html(self, url: str) -> str:
        """Fetches HTML content from a given URL with rate-limiting."""
        time.sleep(self.delay)
        try:
            req = urllib.request.Request(url, headers=self.headers)
            with urllib.request.urlopen(req) as response:
                return response.read().decode('utf-8')
        except Exception as e:
            raise Exception(f"Failed to fetch {url}: {e}")

    def extract_links(self, html: str, base_url: str) -> list:
        """Extracts all <a href="..."> links from the page content."""
        # Simple regex to find href attributes in <a> tags
        pattern = re.compile(r'<a\s+(?:[^>]*?\s+)?href=["\']([^"\']*)["\']', re.IGNORECASE)
        links = pattern.findall(html)
        return [urljoin(base_url, link) for link in links]

    def extract_text_by_tag(self, html: str, tag: str) -> list:
        """Extracts text content from specific HTML tags."""
        pattern = re.compile(f'<{tag}\\b[^>]*>(.*?)</{tag}>', re.IGNORECASE | re.DOTALL)
        return pattern.findall(html)

class TestPoliteScraper(unittest.TestCase):
    def setUp(self):
        self.scraper = PoliteScraper(delay=0.1)
        self.mock_html = """
        <html>
            <body>
                <h1>Title</h1>
                <p>Hello world!</p>
                <p>Another paragraph.</p>
                <a href="https://example.com/page1">Link 1</a>
                <a href="/relative/path">Link 2</a>
            </body>
        </html>
        """

    @patch('urllib.request.urlopen')
    def test_fetch_html(self, mock_urlopen):
        mock_response = MagicMock()
        mock_response.read.return_value = b"<html><body>Test</body></html>"
        mock_response.__enter__.return_value = mock_response
        mock_urlopen.return_value = mock_response

        content = self.scraper.fetch_html("http://test.com")
        self.assertEqual(content, "<html><body>Test</body></html>")

    def test_extract_links(self):
        links = self.scraper.extract_links(self.mock_html, "https://example.com")
        self.assertIn("https://example.com/page1", links)
        self.assertIn("https://example.com/relative/path", links)

    def test_extract_text_by_tag(self):
        p_texts = self.scraper.extract_text_by_tag(self.mock_html, "p")
        self.assertEqual(len(p_texts), 2)
        self.assertIn("Hello world!", p_texts[0])
        
        h1_texts = self.scraper.extract_text_by_tag(self.mock_html, "h1")
        self.assertEqual(h1_texts[0], "Title")

    def test_rate_limiting(self):
        self.scraper.delay = 0.2
        start_time = time.time()
        # We don't call fetch_html here to avoid network, just checking logic if we were to
        # But since fetch_html calls sleep, we test it via mock
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = b"data"
            mock_response.__enter__.return_value = mock_response
            mock_urlopen.return_value = mock_response
            
            self.scraper.fetch_html("http://test.com")
            end_time = time.time()
            self.assertGreaterEqual(end_time - start_time, 0.2)

if __name__ == "__main__":
    # Run tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestPoliteScraper)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    
    if result.wasSuccessful():
        print("SCRAPER_LIB_OK")
    else:
        exit(1)
