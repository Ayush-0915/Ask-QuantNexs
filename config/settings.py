from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
VECTORSTORE_DIR = BASE_DIR / "data" / "vectorstore"
INDEX_PATH = VECTORSTORE_DIR / "index.faiss"
METADATA_PATH = VECTORSTORE_DIR / "metadata.pkl"

# Chunking
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60

# Embeddings
EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
EMBEDDING_DIM = 384

# Retrieval
TOP_K = 6
SIMILARITY_THRESHOLD = 0.24   # calibrated on 20 valid and 10 off-topic questions: lowest valid 0.268

# LLM
LLM_MODEL = "gemma2:9b"             # default local Ollama model
GROQ_MODEL = "openai/gpt-oss-20b"   # default online Groq model (free tier)
OLLAMA_URL = "http://localhost:11434"

VERIFY_ANSWERS = False
