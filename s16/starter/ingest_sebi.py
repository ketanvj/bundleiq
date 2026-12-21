"""
ingest_sebi.py — Build TRAI regulation vectorstore for BundleIQ S16

Loads all .md files from data/trai_regulations/ and embeds them into
a persistent ChromaDB vectorstore at data/trai_vectorstore/.

Run once before the first class session:
    cd s16/starter
    python ingest_sebi.py

The vectorstore is gitignored (data/trai_vectorstore/) — regenerate it
locally before each class using this script.
"""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

REGULATIONS_DIR  = Path(__file__).parent / "data" / "trai_regulations"
VECTORSTORE_PATH = Path(__file__).parent / "data" / "trai_vectorstore"
EMBED_MODEL      = "all-MiniLM-L6-v2"


def ingest() -> None:
    md_files = sorted(REGULATIONS_DIR.glob("*.md"))
    if not md_files:
        print(f"[Ingest] No .md files found in {REGULATIONS_DIR}")
        return

    print(f"[Ingest] Loading {len(md_files)} regulation files…")
    documents = []
    for path in md_files:
        loader = TextLoader(str(path), encoding="utf-8")
        docs   = loader.load()
        for doc in docs:
            doc.metadata["source"] = path.name  # just the filename, for Track 1 lookup
        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks   = splitter.split_documents(documents)
    print(f"[Ingest] Split into {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_PATH),
    )
    print(f"[Ingest] Vectorstore saved to {VECTORSTORE_PATH}")
    print(f"[Ingest] Collection size: {vectorstore._collection.count()} chunks")


if __name__ == "__main__":
    ingest()
