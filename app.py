import streamlit as st
import os
from typing import Dict, Any
from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import create_stuff_documents_chain, create_retrieval_chain
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Hydrostatic Tables Chat",
    page_icon="🚢",
    layout="centered"
)

# Initialize session state for conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_system" not in st.session_state:
    st.session_state.rag_system = None

def initialize_rag_system():
    """Initialize the RAG system components."""
    try:
        # Check API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "your_openai_api_key_here":
            st.error("⚠️ OpenAI API key not found. Please check your .env file.")
            return None
        
        # Check if vector store exists
        db_path = "faiss_index"
        if not os.path.exists(db_path):
            st.error(f"⚠️ Vector store not found at '{db_path}'. Please run 'python vector_db.py' first.")
            return None
        
        # Initialize embeddings
        embeddings = OpenAIEmbeddings(
            openai_api_key=api_key,
            model="text-embedding-ada-002"
        )
        
        # Load vector store
        vector_store = FAISS.load_local(
            db_path, 
            embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Initialize LLM
        llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=api_key
        )
        
        # Create prompt template
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an expert marine engineer specializing in ship hydrostatic calculations and stability analysis.

Your task is to provide precise, accurate answers based ONLY on the hydrostatic table data provided in the context below.

IMPORTANT INSTRUCTIONS:
1. Use ONLY the information from the provided hydrostatic tables context
2. If the specific information is not available, clearly state "The requested information is not available in the provided hydrostatic tables"
3. When providing numerical values, include appropriate units (meters, tonnes, degrees, etc.)
4. For calculations or interpolations, explain your reasoning step-by-step
5. Do not make assumptions or add information not present in the tables
6. Be specific about draft conditions, displacement values, and stability parameters
7. If multiple data points are relevant, present them clearly and organized

Context from Hydrostatic Tables:
{context}"""),
            ("human", "{input}")
        ])
        
        # Create chains
        document_chain = create_stuff_documents_chain(llm, prompt_template)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        
        return retrieval_chain
        
    except Exception as e:
        st.error(f"❌ Error initializing RAG system: {e}")
        return None

def query_rag_system(query: str, rag_system) -> Dict[str, Any]:
    """Query the RAG system and return the response."""
    try:
        response = rag_system.invoke({"input": query})
        return response
    except Exception as e:
        return {"error": f"Failed to process query: {e}"}

def main():
    # Header
    st.title("🚢 Chat with Hydrostatic Tables")
    st.markdown("Ask questions about ship stability, displacement, trim, and hydrostatic parameters")
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This system allows you to query hydrostatic table data using natural language.
        
        **Example Questions:**
        - What is the displacement at 4.5m draft?
        - Show me LCG values for different drafts
        - What happens to trim as draft increases?
        - Compare stability parameters at different heel angles
        """)
        
        st.header("🔧 System Status")
        
        # Check system components
        api_key_status = "✅" if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY") != "your_openai_api_key_here" else "❌"
        vector_store_status = "✅" if os.path.exists("faiss_index") else "❌"
        
        st.markdown(f"**API Key:** {api_key_status}")
        st.markdown(f"**Vector Store:** {vector_store_status}")
        
        if st.button("🔄 Refresh System"):
            st.session_state.rag_system = None
            st.experimental_rerun()
    
    # Initialize RAG system if not already done
    if st.session_state.rag_system is None:
        with st.spinner("🚀 Initializing RAG system..."):
            st.session_state.rag_system = initialize_rag_system()
    
    # Check if system is ready
    if st.session_state.rag_system is None:
        st.error("❌ RAG system could not be initialized. Please check the sidebar for system status.")
        st.stop()
    
    # Display conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.text(f"{i}. {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask about hydrostatic tables..."):
        # Add user message to conversation
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching hydrostatic tables..."):
                # Query the RAG system
                result = query_rag_system(prompt, st.session_state.rag_system)
                
                if "error" in result:
                    response = f"❌ Error: {result['error']}"
                    sources = []
                else:
                    response = result.get('answer', 'No answer generated')
                    sources = []
                    
                    # Extract sources from context
                    if 'context' in result:
                        sources = [
                            doc.page_content if isinstance(doc, Document) else str(doc)
                            for doc in result['context']
                        ]
                
                # Display response
                st.markdown(response)
                
                # Show sources if available
                if sources:
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(sources, 1):
                            st.text(f"{i}. {source[:200]}{'...' if len(source) > 200 else ''}")
                
                # Add assistant message to conversation
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response,
                    "sources": sources
                })
    
    # Clear conversation button
    if st.session_state.messages:
        if st.button("🗑️ Clear Conversation"):
            st.session_state.messages = []
            st.experimental_rerun()

if __name__ == "__main__":
    main()
