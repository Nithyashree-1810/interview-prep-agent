# Load .env before anything imports LangChain/LangSmith, so tracing flags are read correctly.
from dotenv import load_dotenv

load_dotenv()
