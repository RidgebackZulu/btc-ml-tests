from openai import OpenAI
import time
import os

# Initialize both clients with their respective API keys and models
client_1 = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="",
)

client_2 = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="",
)

# Initial prompt to kickstart the conversation
initial_prompt = "Debate the subject of Bitcoin vs gold. For each response prepend a counter number starting at 1 and incrementing by one on each response. No more than 20 total responses. At the condition of 20 responses, stop responding."
print(f"[Initial Prompt -> Meta]: {initial_prompt}\n")

# Create log file with descriptive name
log_filename = "1_log.txt"


# Function to get responses from an LLM and wait indefinitely until it responds
def get_response(client, model, message):
    while True:
        try:
            completion = client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": "<YOUR_SITE_URL>",  # Optional
                    "X-Title": "<YOUR_SITE_NAME>",       # Optional
                },
                model=model,
                messages=[{"role": "user", "content": message}]
            )
            response_content = completion.choices[0].message.content
            if response_content.strip():  # ensure response is not empty
                return response_content
        except Exception as e:
            print(f"Waiting due to: {e}")
        time.sleep(5)

# Models used
model_1 = "meta-llama/llama-4-maverick"
model_2 = "google/gemma-3-4b-it"

# Start conversation with initial prompt sent to client 1
current_message = initial_prompt
current_client, current_model, current_name = client_1, model_1, "Meta"
next_client, next_model, next_name = client_2, model_2, "Gemma"

# Open log file and begin logging
with open(log_filename, "w") as log_file:
    log_file.write(f"[Initial Prompt -> Meta]: {initial_prompt}\n\n")

    # Loop for conversation
    for turn in range(150):  # adjust the number of exchanges as desired
        response = get_response(current_client, current_model, current_message)
        formatted_response = f"[{current_name}]~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~:\n {response}\n"
        print(formatted_response)

        # Log to file
        log_file.write(formatted_response + "\n")
        log_file.flush()

        # Switch clients
        current_message = response
        current_client, current_model, current_name, next_client, next_model, next_name = \
            next_client, next_model, next_name, current_client, current_model, current_name

        # Small delay to avoid hitting API limits
        time.sleep(2)
