import os
from dotenv import load_dotenv
from openai import OpenAI
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

# Load env
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-large"
EMBD_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    documents = SimpleDirectoryReader(input_files=[path]).load_data()

    texts = [doc.text for doc in documents if doc.text]

    chunks = []
    for t in texts:
        chunks.extend(splitter.split_texts([t]))

    return chunks


def embed_text(texts: list[str], batch_size: int = 100):
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=batch,
        )

        all_embeddings.extend([item.embedding for item in response.data])

    return all_embeddings