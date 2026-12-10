import os

from dotenv import load_dotenv

load_dotenv()


def main():
    print("Hello from langchain-course!")
    print("GEMINI_API_KEY:", os.getenv("GEMINI_API_KEY") is not None)


if __name__ == "__main__":
    main()
