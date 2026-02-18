import requests
from bs4 import BeautifulSoup
import csv
import time

# Base URL for constructing full URLs.
BASE_URL = "https://www.easternplumbingsupply.com/"

# Fixed list of category paths.
category_paths = [
    "catalog/products/Building-Materials/dept-2RA",
    "catalog/products/Chemicals-Lubricants-Sealants/dept-2RG",
    "catalog/products/Fittings-For-Pipe-Tubing/dept-2RM",
    "catalog/products/Fixtures/dept-2S6",
    "catalog/products/Grease-Traps/dept-2SJ",
    "catalog/products/Pipe-Tubing/dept-2SL",
    "catalog/products/Pipe-Insulation/dept-2ST",
    "catalog/products/Tools-Supplies/dept-2SW",
    "catalog/products/Valves-Backflow-Products/dept-2SZ",
    "catalog/products/Water-Heaters/dept-2T4",
    "catalog/shop/American-Standard-China/mfr-2W4",
    "catalog/shop/American-Standard-Brass/mfr-2W5",
    "catalog/shop/AO-Smith/mfr-2W6",
    "catalog/shop/Apollo/mfr-2W7",
    "catalog/shop/AY-McDonald/mfr-2W8",
    "catalog/shop/Bemis-Church/mfr-2W9",
    "catalog/shop/Brasscraft/mfr-2WA",
    "catalog/shop/Centoco/mfr-2WB",
    "catalog/shop/Chronomite-Water-Heaters/mfr-2WC",
    "catalog/shop/Dearborn/mfr-2WD",
    "catalog/shop/E-L-Mustee/mfr-2WE",
    "catalog/shop/Elkay/mfr-2WF",
    "catalog/shop/Fluidmaster/mfr-2WG",
    "catalog/shop/Gene-Rich/mfr-2WH",
    "catalog/shop/General-Pipe-Cleaners/mfr-2WI",
    "catalog/shop/Guardian-Equipment/mfr-2WJ",
    "catalog/shop/Insinkerator/mfr-2WK",
    "catalog/shop/IPS-Corp/mfr-2WL",
    "catalog/shop/Josam/mfr-2WM",
    "catalog/shop/Krowne/mfr-2WN",
    "catalog/shop/Leonard-Valves/mfr-2WO",
    "catalog/shop/Little-Giant-Pumps/mfr-2WP",
    "catalog/shop/Milwaukee/mfr-2WQ",
    "catalog/shop/Moen/mfr-2WR",
    "catalog/shop/Navien/mfr-2WS",
    "catalog/shop/Noritz-Heaters/mfr-2WT",
    "catalog/shop/Oasis-Coolers/mfr-2WU",
    "catalog/shop/Olympia-Faucets/mfr-2WV",
    "catalog/shop/Ridgid/mfr-2WW",
    "catalog/shop/Schier/mfr-2WX",
    "catalog/shop/Sloan/mfr-2WY",
    "catalog/shop/T-S-Brass/mfr-2WZ",
    "catalog/shop/Taco-Pumps/mfr-2X0",
    "catalog/shop/Vesta/mfr-2X1",
    "catalog/shop/Watts/mfr-2X2",
    "catalog/shop/Woodford-Manufacturing/mfr-2X3"
]

# Use a modern browser User-Agent.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/90.0.4430.212 Safari/537.36"
    )
}

def get_soup(url):
    """Fetch a URL using a modern browser User-Agent and return a BeautifulSoup object."""
    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None

def extract_subcategory_links(category_url):
    """
    Extract subcategory page URLs from a category page.
    Looks for links under the <ul class="catDDThumbs"> element.
    """
    soup = get_soup(category_url)
    if not soup:
        return []
    ul = soup.find("ul", class_="catDDThumbs")
    if not ul:
        print(f"No <ul class='catDDThumbs'> found on {category_url}")
        return []
    links = set()
    for a in ul.find_all("a", href=True):
        href = a["href"].strip()
        if href:
            if href.startswith("/"):
                href = BASE_URL.rstrip("/") + href
            elif not href.startswith("http"):
                href = BASE_URL + href
            links.add(href)
    return list(links)

def extract_product_links(page_url):
    """
    Extract product detail page URLs from a subcategory page.
    Assumes product links include 'path=product' in their URL.
    """
    soup = get_soup(page_url)
    if not soup:
        return []
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "path=product" in href:
            if href.startswith("/"):
                href = BASE_URL.rstrip("/") + href
            elif not href.startswith("http"):
                href = BASE_URL + href
            links.add(href)
    return list(links)

def scrape_product_details(product_url):
    """
    Visit a product detail page and extract its description and UPC.
    Skips products with no UPC.
    """
    soup = get_soup(product_url)
    if not soup:
        return None
    
    # Extract description from either 'div.description' or 'div.description-box'.
    description = "N/A"
    desc_div = soup.find("div", class_="description")
    if desc_div:
        description = desc_div.get_text(separator=" ", strip=True).replace("Description:", "").strip()
    else:
        desc_box = soup.find("div", class_="description-box")
        if desc_box:
            description = desc_box.get_text(separator=" ", strip=True).replace("Description:", "").strip()
    
    # Extract UPC from a <p> tag with class 'upc'.
    upc = None
    upc_tag = soup.find("p", class_="upc")
    if upc_tag:
        upc = upc_tag.get_text(strip=True).replace("UPC:", "").strip()
    
    if not upc:
        print(f"Skipping {product_url} due to missing UPC")
        return None
    
    return {
        "URL": product_url,
        "Description": description,
        "UPC": upc
    }

def main():
    all_product_data = []
    
    # Loop over each fixed category URL.
    for category_path in category_paths:
        category_url = BASE_URL + category_path
        print(f"Processing category: {category_url}")
        
        # Get subcategory links from the category page.
        subcat_links = extract_subcategory_links(category_url)
        print(f"  Found {len(subcat_links)} subcategory links on category page.")
        
        # For each subcategory page, extract product links.
        for subcat_url in subcat_links:
            print(f"    Processing subcategory: {subcat_url}")
            product_links = extract_product_links(subcat_url)
            print(f"      Found {len(product_links)} product links in subcategory.")
            
            # For each product detail page, scrape details.
            for prod_url in product_links:
                print(f"        Scraping product: {prod_url}")
                product_data = scrape_product_details(prod_url)
                if product_data:
                    all_product_data.append(product_data)
                time.sleep(0.5)  # Delay between product page requests.
            time.sleep(1)  # Delay between subcategory pages.
        time.sleep(1)  # Delay between main category pages.
    
    # Save the collected product data to CSV.
    csv_filename = "products.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["URL", "Description", "UPC"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_product_data)
    
    print(f"Saved {len(all_product_data)} products with UPC to {csv_filename}")

if __name__ == "__main__":
    main()
