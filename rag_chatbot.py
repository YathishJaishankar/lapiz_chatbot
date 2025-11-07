import os
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFaceHub
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class RAGChatbot:
    def __init__(self, document_path, model_name="google/flan-t5-base"):
        """
        Initialize the RAG-based chatbot.
        
        Args:
            document_path (str): Path to the document for retrieval
            model_name (str): Name of the pre-trained model to use
        """
        self.document_path = document_path
        self.model_name = model_name
        self.qa_chain = None
        self.retriever = None
        self.initialize_rag_system()
    
    def load_and_split_document(self):
        """Load and split the document into chunks."""
        # Load the document
        loader = TextLoader(self.document_path)
        documents = loader.load()
        
        # Split the document into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        return text_splitter.split_documents(documents)
    
    def initialize_rag_system(self):
        """Initialize the RAG system with document embeddings and retriever."""
        # Load and split the document
        documents = self.load_and_split_document()
        
        # Initialize embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
        
        # Create vector store
        vectorstore = FAISS.from_documents(documents, embeddings)
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Initialize the language model
        llm = HuggingFaceHub(
            repo_id=self.model_name,
            model_kwargs={"temperature": 0.1, "max_length": 512}
        )
        
        # Create a prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.

        Context: {context}

        Question: {question}
        Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        # Create the QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
    def get_response(self, query):
        """
        Get a response from the chatbot.
        
        Args:
            query (str): User's question
            
        Returns:
            dict: Response containing the answer and source documents
        """
        if not self.qa_chain:
            return {"answer": "Error: RAG system not properly initialized.", "sources": []}
        
        result = self.qa_chain({"query": query})
        return {
            "answer": result["result"],
            "sources": [doc.metadata for doc in result["source_documents"]]
        }

def main():
    # Initialize the chatbot with the sample document
    print("Initializing RAG Chatbot...")
    chatbot = RAGChatbot("sample_document.txt")
    
    print("\nRAG Chatbot initialized. Type 'exit' to quit.")
    print("You can ask questions about the document content.")
    print("-" * 50)
    
    # Chat loop
    while True:
        query = input("\nYour question: ").strip()
        
        if query.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        if not query:
            continue
            
        # Get and display the response
        response = chatbot.get_response(query)
        print("\nAnswer:", response["answer"])
        
        # Display sources if available
        if response["sources"]:
            print("\nSources:")
            for i, source in enumerate(response["sources"], 1):
                print(f"{i}. Page {source.get('page', 'N/A')} - {source.get('source', 'Unknown source')}")

if __name__ == "__main__":
    main()
