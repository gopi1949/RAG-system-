"""
RAG System
Index documents and answer questions using Pinecone + Claude.
"""

import os
import json
import hashlib
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

import click
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from langchain_anthropic import ChatAnthropic
from langchain.schema import HumanMessage, SystemMessage

load_dotenv(override=True)


# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_NAME = "document-rag"
LLM_MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are a helpful document assistant.
Answer questions based ONLY on the provided context.
If the context doesn't have the answer, say so.
Quote specific facts and numbers from the context."""


@dataclass
class SearchResult:
    chunk_id: str
    content: str
    chunk_type: str
    page: int
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    sources: list


class RAGSystem:
    """RAG system for document Q&A."""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        
        # Check API key
        self.api_key = os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY not set in .env")
        
        # Lazy loaded
        self._embedder = None
        self._pinecone = None
        self._index = None
        self._llm = None
    
    def log(self, msg):
        if self.verbose:
            click.echo(msg)
    
    # Lazy loading
    @property
    def embedder(self):
        if not self._embedder:
            self.log(f"🔧 Loading embedding model: {EMBEDDING_MODEL}")
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder
    
    @property
    def pinecone(self):
        if not self._pinecone:
            self.log("🔧 Connecting to Pinecone...")
            self._pinecone = Pinecone(api_key=self.api_key)
        return self._pinecone
    
    @property
    def index(self):
        if not self._index:
            # Create if needed
            existing = [i.name for i in self.pinecone.list_indexes()]
            if INDEX_NAME not in existing:
                self.log(f"📦 Creating index: {INDEX_NAME}")
                dim = self.embedder.get_sentence_embedding_dimension()
                self.pinecone.create_index(
                    name=INDEX_NAME,
                    dimension=dim,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
            self._index = self.pinecone.Index(INDEX_NAME)
        return self._index
    
    @property
    def llm(self):
        if not self._llm:
            self.log("🔧 Initializing Claude...")
            self._llm = ChatAnthropic(model=LLM_MODEL, temperature=0.1)
        return self._llm
    
    def embed(self, texts):
        """Embed text(s)."""
        if isinstance(texts, str):
            return self.embedder.encode(texts).tolist()
        return self.embedder.encode(texts).tolist()
    
    def index_chunks(self, chunks_path, namespace="default", doc_id=None):
        """Index chunks into Pinecone."""
        chunks_path = Path(chunks_path)
        if not chunks_path.exists():
            raise FileNotFoundError(f"Not found: {chunks_path}")
        
        with open(chunks_path) as f:
            chunks = json.load(f)
        
        if not chunks:
            raise ValueError("No chunks in file")
        
        doc_id = doc_id or hashlib.md5(str(chunks_path).encode()).hexdigest()[:12]
        
        self.log(f"\n{'='*60}")
        self.log("  INDEXING INTO PINECONE")
        self.log(f"{'='*60}")
        self.log(f"📄 File: {chunks_path}")
        self.log(f"🏷️  Doc ID: {doc_id}")
        self.log(f"📦 Namespace: {namespace}")
        self.log(f"📊 Chunks: {len(chunks)}")
        
        # Generate embeddings
        self.log("\n🧠 Generating embeddings...")
        texts = [c["content"] for c in chunks]
        embeddings = self.embed(texts)
        self.log(f"✅ Generated {len(embeddings)} embeddings")
        
        # Prepare vectors
        vectors = []
        for chunk, emb in zip(chunks, embeddings):
            content = chunk["content"][:8000]  # Pinecone metadata limit
            vectors.append({
                "id": f"{doc_id}_{chunk['chunk_id']}",
                "values": emb,
                "metadata": {
                    "doc_id": doc_id,
                    "chunk_id": chunk["chunk_id"],
                    "content": content,
                    "chunk_type": chunk.get("chunk_type", "text"),
                    "page": chunk.get("page", 1)
                }
            })
        
        # Upload in batches
        self.log("\n📤 Uploading...")
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i+batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
            self.log(f"  ├─ Batch {i//batch_size + 1} uploaded")
        
        self.log(f"\n✅ Indexed {len(chunks)} chunks")
        return {"doc_id": doc_id, "chunks": len(chunks)}
    
    def search(self, query, top_k=5, namespace="default"):
        """Search for relevant chunks."""
        embedding = self.embed(query)
        results = self.index.query(
            vector=embedding,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True
        )
        
        return [
            SearchResult(
                chunk_id=m.metadata.get("chunk_id", m.id),
                content=m.metadata.get("content", ""),
                chunk_type=m.metadata.get("chunk_type", "text"),
                page=m.metadata.get("page", 1),
                score=m.score
            )
            for m in results.matches
        ]
    
    def ask(self, question, top_k=5, namespace="default"):
        """Ask a question and get an answer."""
        self.log(f"\n❓ {question}")
        self.log("🔍 Searching...")
        
        results = self.search(question, top_k, namespace)
        
        if not results:
            return Answer(question, "No relevant information found.", [])
        
        # Build context
        context_parts = []
        for i, r in enumerate(results):
            context_parts.append(f"[Source {i+1} - Page {r.page}]\n{r.content}")
        context = "\n\n---\n\n".join(context_parts)
        
        # Generate answer
        self.log("🤖 Generating answer...")
        user_msg = f"""Context from document:
{context}

Question: {question}

Answer based ONLY on the context above."""

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_msg)
        ]
        response = self.llm.invoke(messages)
        
        return Answer(question, response.content, results)
    
    def chat(self, namespace="default"):
        """Interactive chat session."""
        click.echo(f"\n{'='*60}")
        click.echo("  📚 RAG Q&A - Interactive Chat")
        click.echo(f"{'='*60}")
        click.echo("\nCommands: 'quit' to exit, 'stats' for index info\n")
        
        show_sources = True
        
        while True:
            try:
                q = click.prompt("💬 You", default="", show_default=False)
                
                if not q.strip():
                    continue
                if q.lower() in ['quit', 'exit', 'q']:
                    click.echo("👋 Bye!")
                    break
                if q.lower() == 'stats':
                    stats = self.index.describe_index_stats()
                    click.echo(f"Vectors: {stats.total_vector_count}")
                    continue
                if q.lower() == 'sources off':
                    show_sources = False
                    continue
                if q.lower() == 'sources on':
                    show_sources = True
                    continue
                
                answer = self.ask(q, namespace=namespace)
                
                click.echo(f"\n🤖 {answer.answer}")
                
                if show_sources and answer.sources:
                    click.echo("\n📚 Sources:")
                    for i, s in enumerate(answer.sources[:3]):
                        click.echo(f"   [{i+1}] Page {s.page} ({s.chunk_type}) - {s.score:.2f}")
                click.echo()
                
            except KeyboardInterrupt:
                click.echo("\n👋 Bye!")
                break
    
    def stats(self):
        """Get index statistics."""
        stats = self.index.describe_index_stats()
        return {
            "vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "namespaces": dict(stats.namespaces) if stats.namespaces else {}
        }


def fast_extract_pdf(pdf_path, verbose=True):
    """Fast text extraction from PDF (no OCR)."""
    import fitz
    
    doc = fitz.open(pdf_path)
    chunks = []
    
    if verbose:
        click.echo(f"📑 Processing {len(doc)} pages...")
    
    for page_num, page in enumerate(doc, 1):
        text = page.get_text()
        
        if text.strip():
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip() and len(p) > 50]
            for i, para in enumerate(paragraphs):
                chunks.append({
                    "chunk_id": f"p{page_num}_c{i}_text",
                    "content": para,
                    "chunk_type": "text",
                    "bbox": {"left": 0, "top": 0, "right": 1, "bottom": 1},
                    "page": page_num,
                    "reading_order": i,
                    "confidence": 1.0
                })
        
        if verbose and page_num % 20 == 0:
            click.echo(f"  ├─ {page_num}/{len(doc)} pages")
    
    doc.close()
    if verbose:
        click.echo(f"  └─ {len(chunks)} chunks extracted")
    
    return chunks


# CLI
@click.group()
def cli():
    """RAG System - Index documents and answer questions."""
    pass


@cli.command()
@click.argument("chunks_file", type=click.Path(exists=True))
@click.option("-n", "--namespace", default="default", help="Namespace")
def index(chunks_file, namespace):
    """Index chunks into Pinecone."""
    rag = RAGSystem()
    stats = rag.index_chunks(chunks_file, namespace)
    click.echo(f"\n✅ Indexed {stats['chunks']} chunks")


@cli.command()
@click.argument("question")
@click.option("-n", "--namespace", default="default")
@click.option("-k", "--top-k", default=5)
def ask(question, namespace, top_k):
    """Ask a question."""
    rag = RAGSystem()
    answer = rag.ask(question, top_k, namespace)
    
    click.echo(f"\n🤖 {answer.answer}")
    
    if answer.sources:
        click.echo("\n📚 Sources:")
        for i, s in enumerate(answer.sources[:3]):
            click.echo(f"   [{i+1}] Page {s.page} - {s.score:.2f}")


@cli.command()
@click.option("-n", "--namespace", default="default")
def chat(namespace):
    """Start interactive chat."""
    rag = RAGSystem()
    rag.chat(namespace)


@cli.command()
def stats():
    """Show index statistics."""
    rag = RAGSystem()
    s = rag.stats()
    click.echo(f"\n📊 Index: {INDEX_NAME}")
    click.echo(f"   Vectors: {s['vectors']}")
    click.echo(f"   Dimension: {s['dimension']}")
    if s['namespaces']:
        click.echo("   Namespaces:")
        for ns, info in s['namespaces'].items():
            click.echo(f"     • {ns}: {info.vector_count}")


@cli.command()
@click.argument("document", type=click.Path(exists=True))
@click.option("-o", "--output", default="./rag_output")
@click.option("-n", "--namespace", default="default")
@click.option("--fast", is_flag=True, help="Fast mode (text PDFs only)")
@click.option("--no-vlm", is_flag=True)
def pipeline(document, output, namespace, fast, no_vlm):
    """Full pipeline: Extract -> Index -> Chat."""
    click.echo(f"\n{'='*60}")
    click.echo("  🚀 RAG PIPELINE")
    click.echo(f"{'='*60}")
    
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract
    doc_path = Path(document)
    if fast and doc_path.suffix.lower() == '.pdf':
        click.echo("\n📄 Step 1: Fast extracting...")
        chunks = fast_extract_pdf(str(doc_path))
        chunks_file = out / "chunks.json"
        with open(chunks_file, "w") as f:
            json.dump(chunks, f, indent=2)
        click.echo(f"✅ {len(chunks)} chunks")
    else:
        from rag_document_extractor import Extractor
        click.echo("\n📄 Step 1: Extracting (OCR mode)...")
        extractor = Extractor(use_vlm=not no_vlm)
        result = extractor.extract(document, output)
        result.save(output)
        chunks_file = out / "chunks.json"
    
    # Step 2: Index
    click.echo("\n📦 Step 2: Indexing...")
    rag = RAGSystem()
    rag.index_chunks(str(chunks_file), namespace)
    
    # Step 3: Chat
    click.echo("\n💬 Step 3: Chat")
    rag.chat(namespace)


if __name__ == "__main__":
    cli()
