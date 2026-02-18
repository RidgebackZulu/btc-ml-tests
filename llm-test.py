import requests
import json
import time  # Optional, to avoid hitting the API too rapidly

# API endpoint
url = "https://kizixtvphdxjthuveavr.supabase.co/functions/v1/check"

# Headers
headers = {
    "Content-Type": "application/json"
}

# Payload base (excluding prompt for variation if needed)
api_key = ""

for i in range(1000):
    data = {
        "prompt": "I like food",
        "apiKey": api_key
    }

    try:
        response = requests.post(url, headers=headers, json=data, timeout=10)
        print(f"[{i+1}/1000] Status Code:", response.status_code)
        try:
            print("Response JSON:", response.json())
        except json.JSONDecodeError:
            print("Response Text:", response.text)
    except requests.RequestException as e:
        print(f"[{i+1}/1000] Request failed:", str(e))

    # Optional delay to avoid hammering the server too hard
    time.sleep(0.1)
