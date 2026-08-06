import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from qdrant_client.models import Distance, VectorParams
from app.core.db import db_pools
from app.core.config import settings

# Name for our vector collection in Qdrant
COLLECTION_NAME = "enterprise_knowledge"

# Use local fast embeddings (runs on CPU without requiring an OpenAI API key)
embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# LLM for generation (Groq - free tier, fast)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=settings.GROQ_API_KEY)

SYSTEM_PROMPT = """You are an Enterprise AI Co-Pilot. Answer the user's question accurately based strictly on the provided context.
If the context does not contain enough information, say you don't know based on internal policies.

Context:
{context}
"""


async def init_qdrant_collection():
    """Ensures the Qdrant vector collection exists."""
    client = db_pools.qdrant_client
    collections = await client.get_collections()
    collection_names = [c.name for c in collections.collections]

    if COLLECTION_NAME not in collection_names:
        # BAAI/bge-small-en-v1.5 produces 384-dimensional vectors
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )
        print(f"📦 Created Qdrant collection: '{COLLECTION_NAME}'")


async def ingest_document(file_path: str):
    """Loads a document, chunks it, generates embeddings, and uploads to Qdrant."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # 1. Load Document
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    # 2. Chunk Document into Overlapping Windows
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(docs)
    print(f"📄 Split {file_path} into {len(chunks)} chunks.")

    # 3. Generate Embeddings & Prepare Qdrant Payloads
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    points = []
    for idx, (text, vector) in enumerate(zip(texts, vectors)):
        points.append({
            "id": idx + 1,
            "vector": vector,
            "payload": {
                "content": text,
                "source": file_path
            }
        })

    # 4. Upsert into Qdrant
    await db_pools.qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print(f"✅ Successfully ingested {len(points)} vector chunks into Qdrant!")
    return len(points)


async def search_knowledge_base(query: str, limit: int = 3):
    """Searches Qdrant for the most contextually relevant document chunks."""
    # Generate query embedding vector
    query_vector = embeddings.embed_query(query)

    # Execute vector similarity search in Qdrant
    response = await db_pools.qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit
    )

    # Format and return hits
    return [
        {
            "score": point.score,
            "content": point.payload.get("content", ""),
            "source": point.payload.get("source", "")
        }
        for point in response.points
    ]


async def generate_rag_response(query: str) -> str:
    """Retrieves context and generates a natural-language answer using the LLM."""
    results = await search_knowledge_base(query=query, limit=3)

    if not results:
        return "No relevant internal policy documents were found."

    context_text = "\n\n---\n\n".join([item["content"] for item in results])

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])

    chain = prompt | llm
    response = await chain.ainvoke({"context": context_text, "question": query})
    return response.content