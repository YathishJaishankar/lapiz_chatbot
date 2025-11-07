import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Page configuration
st.set_page_config(
    page_title="Lapiz Chatbot",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system (cached for performance)"""
    with st.spinner("🔄 Initializing RAG system..."):
        # Load and split document
        loader = TextLoader("sample_document.txt")
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        
        # Initialize embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Create vector store
        vectorstore = FAISS.from_documents(chunks, embeddings)
        # Use a similarity score threshold to filter out unrelated queries
        retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": 3,
                "score_threshold": 0.25  # Lower threshold for better recall
            }
        )
        
        # Initialize language model - using small model for faster loading
        model_name = "google/flan-t5-small"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        return retriever, tokenizer, model, len(chunks)

def is_valid_question(query):
    """Check if the query is a valid question (not random text)"""
    # Remove extra spaces
    query = query.strip()
    
    # Check if query is empty
    if len(query) == 0:
        return False
    
    # Check if query contains mostly random characters
    words = query.split()
    if len(words) == 0:
        return False
    
    # Check for excessive special characters (brackets, random symbols)
    special_char_ratio = sum(1 for c in query if not c.isalnum() and c not in ' ?,.-!') / max(len(query), 1)
    if special_char_ratio > 0.2:
        return False
    
    # Check if words are mostly gibberish (no vowels pattern)
    # But allow short acronyms like "NLP", "AI", "ML"
    valid_words = 0
    for word in words:
        clean_word = ''.join(c for c in word.lower() if c.isalpha())
        if len(clean_word) > 0:
            vowels = sum(1 for c in clean_word if c in 'aeiou')
            # Real words usually have vowels, but allow short words (acronyms)
            if vowels > 0 or len(clean_word) <= 3:
                valid_words += 1
    
    # At least 60% of words should be valid (lowered for acronyms)
    if len(words) > 0 and (valid_words / len(words)) < 0.6:
        return False
    
    # Check if it has reasonable word structure (not just random characters)
    avg_word_length = sum(len(word) for word in words) / len(words)
    if avg_word_length > 20:  # Random text usually has very long "words"
        return False
    
    return True

def clean_and_format_answer(answer, query, context):
    """Clean and format the answer to be complete and meaningful"""
    answer = answer.strip()
    
    # Remove common prefixes like "ii.", "i.", etc.
    prefixes_to_remove = ['ii.', 'i.', 'a.', 'b.', 'c.', '1.', '2.', '3.', 'ii', 'i']
    for prefix in prefixes_to_remove:
        if answer.lower().startswith(prefix + '.') or answer.lower().startswith(prefix + ' '):
            answer = answer[len(prefix):].strip()
            if answer.startswith('.'):
                answer = answer[1:].strip()
    
    # Check if it's a yes/no question
    query_lower = query.lower()
    is_yes_no = any(query_lower.startswith(word + ' ') for word in ['is', 'are', 'do', 'does', 'can', 'will', 'should', 'has', 'have', 'did', 'was', 'were'])
    
    if is_yes_no:
        # For yes/no questions, provide a complete answer with "Yes" prefix
        # Extract relevant info from context
        sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 30]
        
        # Extract key terms from the question (skip question words)
        question_words = ['is', 'are', 'do', 'does', 'can', 'will', 'should', 'has', 'have', 'did', 'was', 'were', 'we', 'you', 'they']
        query_keywords = [w.lower() for w in query_lower.split() if len(w) > 2 and w.lower() not in question_words]
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            # Check if sentence contains the key terms from the question
            matches = sum(1 for keyword in query_keywords if keyword in sentence_lower)
            if matches >= 2:  # At least 2 keywords match
                answer = f"Yes, {sentence.strip()}."
                break
    
    # For "What is/are" questions, ensure proper sentence structure
    if query_lower.startswith('what is') or query_lower.startswith('what are'):
        # Extract the subject from the question
        subject_match = query_lower.replace('what is', '').replace('what are', '').strip().rstrip('?').strip()
        
        # If answer doesn't start with the subject or article, add proper structure
        if subject_match and not any(answer.lower().startswith(x) for x in [subject_match, 'a ', 'an ', 'the ', subject_match.upper()]):
            # Check if we can find the subject definition in answer
            if len(answer) > 0 and not answer[0].isupper():
                # Capitalize subject if it's an acronym (3 chars or less and all caps in query)
                if len(subject_match) <= 4 and subject_match.replace(' ', '').isalpha():
                    answer = f"{subject_match.upper()} is {answer.lower()}"
                else:
                    # For regular subjects
                    if query_lower.startswith('what are'):
                        answer = f"{subject_match.capitalize()} are {answer.lower()}"
                    else:
                        answer = f"{subject_match.capitalize()} is {answer.lower()}"
    
    # Ensure answer starts with capital letter
    if answer and len(answer) > 0 and answer[0].islower():
        answer = answer[0].upper() + answer[1:]
    
    # Ensure answer ends with proper punctuation
    if answer and answer[-1] not in '.!?':
        answer += '.'
    
    # If answer is still too short or unclear, extract from context
    if len(answer) < 20 or answer.lower() in ['yes.', 'no.', 'a.', 'the.']:
        sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 30]
        if sentences:
            answer = sentences[0].strip() + '.'
    
    return answer
def generate_answer(query, retriever, tokenizer, model):
    """Generate answer using RAG pipeline"""
    # Validate the question first
    if not is_valid_question(query):
        return "Please ask a relevant question about the document. For example: 'What is artificial intelligence?' or 'Explain machine learning'", []

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(query)

    # If nothing relevant was found, guide the user
    if not retrieved_docs:
        return (
            "I don't have enough information from the document to answer that. "
            "Please ask a question related to the provided AI/ML document (e.g., 'What is machine learning?').",
            []
        )
    
    # Combine context
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # Create a better prompt for flan-t5
    # Check if it's a yes/no question for better prompting
    query_lower = query.lower()
    is_yes_no_q = any(query_lower.startswith(word + ' ') for word in ['is', 'are', 'do', 'does', 'can', 'will', 'should', 'has', 'have', 'did', 'was', 'were'])
    
    if is_yes_no_q:
        prompt = f"""Based on the context below, answer this question. If the answer is in the context, start with "Yes" followed by the relevant information. If not in the context, say "I don't have enough information."

Context:
{context}

Question: {query}

Answer:"""
    else:
        prompt = f"""Answer this question using ONLY the information from the context below. Provide a complete, clear sentence.

Context:
{context}

Question: {query}

Answer:"""
    
    # Generate answer with better parameters
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=200,
            min_length=15,
            num_beams=5,
            no_repeat_ngram_size=3,
            early_stopping=True,
            do_sample=False,
            length_penalty=1.0
        )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # For yes/no questions, check if the answer contradicts itself
    # e.g., "No, AI applications are found..." should be "Yes, AI applications are found..."
    if is_yes_no_q:
        # If answer starts with "No" but contains positive information, change to "Yes"
        if answer.lower().startswith('no,') or answer.lower().startswith('no.'):
            # Check if the rest of the answer is actually positive
            rest_of_answer = answer[3:].strip()
            # If it contains actual information (not a negation), it should be "Yes"
            if len(rest_of_answer) > 20 and not any(neg in rest_of_answer.lower()[:50] for neg in ['not', "don't", "doesn't", "cannot", "can't"]):
                answer = f"Yes, {rest_of_answer}"
    
    # Clean up confusing patterns like "No - Yes" or "No. Yes"
    if ' - yes' in answer.lower() or '. yes' in answer.lower():
        # Extract just the "Yes" part
        if 'yes' in answer.lower():
            yes_index = answer.lower().index('yes')
            answer = answer[yes_index:]
    
    # Remove "No - " or "No. " prefix if followed by actual content
    if answer.lower().startswith('no - ') or answer.lower().startswith('no. '):
        answer = answer[5:].strip()
    
    # Clean and format the answer
    answer = clean_and_format_answer(answer, query, context)
    
    # Additional validation: if it's a yes/no question but answer doesn't start with Yes/No
    # or looks wrong, force the yes/no format from context
    if is_yes_no_q:
        # Check if answer is confusing or doesn't start properly
        if (not answer.lower().startswith(('yes', 'no')) or 
            answer.startswith(('Is ', 'Are ', 'Do ', 'Does ', 'Can ', 'What ')) or
            'no - yes' in answer.lower() or
            '. yes' in answer.lower()):
            
            # Extract key terms and find matching sentence
            question_words = ['is', 'are', 'do', 'does', 'can', 'will', 'should', 'has', 'have', 'did', 'was', 'were', 'we', 'you', 'they', 'the', 'in', 'use', 'used']
            query_keywords = [w.lower() for w in query_lower.split() if len(w) > 2 and w.lower() not in question_words]
            
            sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 30]
            best_sentence = None
            max_matches = 0
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                matches = sum(1 for keyword in query_keywords if keyword in sentence_lower)
                if matches > max_matches:
                    max_matches = matches
                    best_sentence = sentence
            
            if best_sentence and max_matches >= 1:
                answer = f"Yes, {best_sentence.strip()}."
    
    return answer, retrieved_docs

def main():
    # Simple header
    st.title("Lapiz Chatbot")
    st.caption("RAG-based Question Answering Chatbot")
    
    # Initialize RAG system
    try:
        retriever, tokenizer, model, num_chunks = initialize_rag_system()
        st.success(f"✅ System ready")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.stop()
    
    # Question input
    st.subheader("Question")
    query = st.text_area(
        "Enter your question:",
        placeholder="e.g., What is artificial intelligence?",
        height=100,
        label_visibility="collapsed"
    )
    
    # Ask button
    if st.button("Ask", type="primary", use_container_width=True):
        if query:
            with st.spinner("Generating answer..."):
                try:
                    answer, retrieved_docs = generate_answer(query, retriever, tokenizer, model)
                    
                    # Display answer
                    st.subheader("Answer")
                    st.info(answer)
                    
                    # Display retrieved chunks only if there are any
                    if retrieved_docs:
                        st.subheader("Retrieved Chunks")
                        for i, doc in enumerate(retrieved_docs, 1):
                            with st.expander(f"Chunk {i}"):
                                st.text(doc.page_content)
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a question!")

if __name__ == "__main__":
    main()
