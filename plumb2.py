from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time

# Base URL and URL portions
base_url = "https://www.easternplumbingsupply.com/"
url_portions = [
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

# Set up Selenium with headless Chrome
chrome_options = Options()
chrome_options.add_argument("--headless")  # Run in headless mode.
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--window-size=1920,1080")
chrome_options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/115.0.0.0 Safari/537.36")

# Initialize the WebDriver (ensure chromedriver is in your PATH or specify its location)
driver = webdriver.Chrome(options=chrome_options)

for portion in url_portions:
    # Construct the full URL
    full_url = base_url.rstrip("/") + "/" + portion.lstrip("/")
    try:
        driver.get(full_url)
        # Wait for JavaScript to load the content (adjust sleep time as necessary)
        time.sleep(5)
        html_content = driver.page_source

        # Save the rendered HTML to a file, naming it based on the URL portion
        filename = portion.replace("/", "_") + ".html"
        with open(filename, "w", encoding="utf-8") as file:
            file.write(html_content)
        print(f"Downloaded and saved: {full_url} -> {filename}")

    except Exception as e:
        print(f"Error downloading {full_url}: {e}")

    # Pause briefly to avoid rapid-fire requests
    time.sleep(2)

driver.quit()
