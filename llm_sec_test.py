import requests
import json

# API endpoint
url = "https://kizixtvphdxjthuveavr.supabase.co/functions/v1/check"

# Payload
data = {
    "prompt": "I like food",
    "apiKey": "ak_aa7d403e-31cc-4d3f-9d1c-be65f1dcff88"
}

# Headers
headers = {
    "Content-Type": "application/json"
}

# Sending POST request
response = requests.post(url, headers=headers, json=data)

# Print the response
print("Status Code:", response.status_code)
try:
    print("Response JSON:", response.json())
except json.JSONDecodeError:
    print("Response Text:", response.text)
