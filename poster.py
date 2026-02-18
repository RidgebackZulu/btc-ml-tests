import requests
import urllib3

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

url = "https://hook.us1.make.com/vy5k777cpaqcc6p9fg34ebr7x0vcnbil"

data = {
    'model': 'gpt-4-turbo',  # or your chosen model
    'messages': [
        {'role': 'system', 'content': 'You are a a data loss prevention filter. Replace and mask with the letter X, any text which looks like a SSN, phone number or address.'},
        {'role': 'user', 'content': 'I like long walks in the park near my house on 456 Main St., I found this written on the ground: 456-342-2322.'}
    ],
    'temperature': 0.7,
}

headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer YOUR_OPENAI_API_KEY"
}

response = requests.post(url, json=data, headers=headers, verify=False)

print(f"Status Code: {response.status_code}")
print(f"Response: {response.text}")
