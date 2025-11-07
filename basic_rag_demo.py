"""
Basic RAG Demo - Simplified version showing core RAG concepts
No complex dependencies - just retrieval and generation
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class BasicRAGDemo:
    def __init__(self, document_path):
        """
        Initialize RAG system.
        
        RAG (Retrieval-Augmented Generation) Architecture:
        ================================================
        1. DOCUMENT PROCESSING: Load and split text into chunks
        2. EMBEDDING: Convert text chunks to vector representations
        3. VECTOR STORE: Store embeddings in FAISS for fast similarity search
        4. RETRIEVAL: Find most relevant chunks for a query
        5. GENERATION: Use LLM with retrieved context to generate answer
        """
        self.document_path = document_path
        print("\n" + "="*70)
        print("INITIALIZING RAG SYSTEM")
        print("="*70)
        self.initialize()
    
    def load_and_split_document(self):
        """Step 1 & 2: Load and split the document into chunks."""
        print("\n[Step 1/4] Loading document...")
        loader = TextLoader(self.document_path)
        documents = loader.load()
        print(f"✓ Document loaded: {len(documents[0].page_content)} characters")
        
        print("\n[Step 2/4] Splitting into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        print(f"✓ Created {len(chunks)} chunks")
        print(f"\nExample chunk:\n  '{chunks[0].page_content[:150]}...'")
        return chunks
    
    def initialize(self):
        """Initialize the RAG system."""
        # Load and split document
        documents = self.load_and_split_document()
        
        # Initialize embeddings
        print("\n[Step 3/4] Loading embedding model...")
        print("  Model: sentence-transformers/all-MiniLM-L6-v2")
        print("  (This converts text to 384-dimensional vectors)")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        print("✓ Embedding model loaded")
        
        # Create vector store
        print("\n[Step 4/4] Creating FAISS vector database...")
        print("  FAISS = Facebook AI Similarity Search")
        print("  Enables fast similarity search across document embeddings")
        self.vectorstore = FAISS.from_documents(documents, embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
        )
        print(f"✓ Vector database created with {len(documents)} document chunks")
        
        # Initialize language model
        print("\n[Step 5/4] Loading language model...")
        print("  Model: google/flan-t5-small")
        print("  (This generates answers based on retrieved context)")
        
        model_name = "google/flan-t5-small"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("✓ Language model loaded")
        
        print("\n" + "="*70)
        print("✓ RAG SYSTEM READY!")
        print("="*70)
    
    def retrieve_relevant_chunks(self, query):
        """Retrieve relevant document chunks for a query."""
        print(f"\n{'='*70}")
        print(f"QUERY: {query}")
        print(f"{'='*70}")
        
        print("\n[RETRIEVAL PHASE]")
        print("1. Converting query to embedding vector")
        print("2. Computing similarity with all document chunks")
        print("3. Retrieving top 3 most similar chunks\n")
        
        retrieved_docs = self.retriever.invoke(query)
        
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"Retrieved Chunk #{i}:")
            print(f"  {doc.page_content[:200]}...")
            print()
        
        return retrieved_docs
    
    def generate_answer(self, query, context_docs):
        """Generate answer using LLM with retrieved context."""
        print("[GENERATION PHASE]")
        print("1. Combining retrieved chunks as context")
        print("2. Creating prompt with context + question")
        print("3. Generating answer using language model\n")
        
        # Combine retrieved documents into context
        context = "\n\n".join([doc.page_content for doc in context_docs])
        
        # Create prompt
        prompt = f"""Answer the question based on the context below. If you cannot answer based on the context, say "I don't have enough information."

Context: {context}

Question: {query}

Answer:"""
        
        # Generate answer
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_length=150,
                num_beams=4,
                early_stopping=True,
                temperature=0.7
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer
    
    def query(self, question):
        """Complete RAG pipeline: retrieve + generate."""
        # Retrieve relevant chunks
        context_docs = self.retrieve_relevant_chunks(question)
        
        # Generate answer
        answer = self.generate_answer(question, context_docs)
        
        print(f"ANSWER: {answer}")
        print("\n" + "-"*70)
        
        return answer

def main():
    print("\n" + "="*70)
    print("BASIC RAG CHATBOT DEMONSTRATION")
    print("="*70)
    print("\nThis demo shows Retrieval-Augmented Generation (RAG) in action.")
    print("No API token required - uses local models!")
    print("\nHow RAG Works:")
    print("1. Split document into chunks")
    print("2. Convert chunks to embeddings (vectors)")
    print("3. Store in vector database (FAISS)")
    print("4. For queries: retrieve similar chunks")
    print("5. Generate answer using LLM + retrieved context")
    
    # Initialize chatbot
    chatbot = BasicRAGDemo("sample_document.txt")
    
    # Demo queries
    queries = [
        "What is artificial intelligence?",
        "Explain machine learning",
        "What are applications of AI?",
    ]
    
    print("\n" + "="*70)
    print("TESTING WITH SAMPLE QUERIES")
    print("="*70)
    
    for query in queries:
        chatbot.query(query)
    
    print("\n" + "="*70)
    print("DEMO COMPLETE!")
    print("="*70)
    print("\nKey Takeaways:")
    print("✓ Document is split into chunks and embedded")
    print("✓ Queries retrieve the most relevant chunks via similarity search")
    print("✓ LLM generates answers using retrieved context")
    print("✓ This ensures answers are grounded in the document content")
    print("✓ RAG combines retrieval (finding info) + generation (creating answer)")

if __name__ == "__main__":
    main()
