import google.generativeai as genai
import os
from dotenv import load_dotenv
load_dotenv()


# Configure API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Create model
model = genai.GenerativeModel("gemini-1.5-flash")

# Call model
response = model.generate_content("Say hello in one sentence.")
print("Gemini says:", response.text)
