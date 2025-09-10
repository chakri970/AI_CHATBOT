import os
from models.llm import get_preferred_model

from dotenv import load_dotenv
load_dotenv()


def main():
    # Force load your preferred provider
    provider = os.getenv("PREFERRED_PROVIDER", "groq")
    print(f" Testing provider: {provider}")

    try:
        model = get_preferred_model(provider)
        messages = [
            {"role": "system", "content": "You are a test AI."},
            {"role": "user", "content": "Say hello in one sentence."}
        ]
        resp = model.invoke(messages)
        print("Response:", resp.content)
    except Exception as e:
        print("Error:", e)


if __name__ == "__main__":
    main()
