import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("AVALAI_API_KEY", "")
MODEL = os.getenv("AVALAI_MODEL", "")
BASE_URL = "https://api.avalai.ir/v1"

if not API_KEY:
    raise ValueError(
        "AVALAI_API_KEY was not found. Check that your .env file "
        "is in the project root and contains AVALAI_API_KEY."
    )

llm = ChatOpenAI(
    api_key=API_KEY, # type: ignore
    base_url=BASE_URL,
    model=MODEL,
)



