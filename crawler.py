import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import random
from collections import deque

def is_same_domain(url, base_domain):
    """Check if URL belongs to the same domain as base_domain."""
    parsed_url = urlparse(url)
    return parsed_url.netloc == base_domain

def crawler(start_url, output_file="crawled_urls.txt"):
    """
    Crawl a website starting from start_url, staying within the same domain.
    
    Args:
        start_url: The URL to start crawling from
        output_file: File to save the crawled URLs
    """
    # Extract domain from the start URL
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    
    # Queue for URLs to be crawled
    url_queue = deque([start_url])
    
    # Set of crawled URLs to avoid duplicates
    crawled_urls = set()
    
    # Set for discovered URLs (both crawled and in queue)
    discovered_urls = set([start_url])
    
    print(f"Starting to crawl {start_url}")
    print(f"Base domain: {base_domain}")
    
    # Open the output file
    with open(output_file, 'w') as f:
        while url_queue:
            # Get next URL to crawl
            current_url = url_queue.popleft()
            print(f"Crawling: {current_url}")
            
            try:
                # Add random delay to be respectful
                time.sleep(random.uniform(1.0, 3.0))
                
                # Send HTTP request
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                    'Accept': 'text/html,application/xhtml+xml,application/xml',
                    'Accept-Language': 'en-US,en;q=0.9',
                }
                response = requests.get(current_url, headers=headers, timeout=10)
                
                # Check if request was successful
                if response.status_code == 200:
                    # Mark URL as crawled
                    crawled_urls.add(current_url)
                    
                    # Save URL to file
                    f.write(current_url + '\n')
                    f.flush()  # Ensure it's written even if the script is interrupted
                    
                    # Parse HTML content
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Find all links
                    for link in soup.find_all('a', href=True):
                        href = link['href']
                        
                        # Join relative URLs with the base URL
                        absolute_url = urljoin(current_url, href)
                        
                        # Skip fragment identifiers and query parameters for comparison
                        parsed_url = urlparse(absolute_url)
                        cleaned_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"
                        
                        # Check if URL is in the same domain and not yet discovered
                        if (is_same_domain(absolute_url, base_domain) and 
                            cleaned_url not in discovered_urls):
                            url_queue.append(absolute_url)
                            discovered_urls.add(cleaned_url)
                            print(f"Added to queue: {absolute_url}")
                
                else:
                    print(f"Failed to fetch {current_url}, status code: {response.status_code}")
            
            except Exception as e:
                print(f"Error crawling {current_url}: {str(e)}")
    
    print(f"Crawling completed. Crawled {len(crawled_urls)} URLs.")
    return crawled_urls

if __name__ == "__main__":
    # Starting URL - the Eastern Plumbing Supply products page
    start_url = "https://www.easternplumbingsupply.com/products"
    
    # Run the crawler
    crawled_urls = crawler(start_url, "eastern_plumbing_urls.txt")
    
    # Print summary
    print(f"Total URLs crawled: {len(crawled_urls)}")
    print(f"Results saved to eastern_plumbing_urls.txt")