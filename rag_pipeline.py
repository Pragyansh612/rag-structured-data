"""
RAG Pipeline Script - Using OpenAI Embeddings
Implements the complete Retrieval-Augmented Generation system
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import create_stuff_documents_chain, create_retrieval_chain
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document

# Load environment variables from .env file
load_dotenv()


def answer_question_from_rag(query: str, db_path: str, model_name: str = "gpt-3.5-turbo") -> Dict[str, Any]:
    """
    Answer a question using the RAG pipeline.
    
    Args:
        query (str): User question
        db_path (str): Path to the FAISS vector store
        model_name (str): OpenAI model name to use
        
    Returns:
        Dict[str, Any]: Answer and metadata from the RAG system
    """
    print(f"Loading RAG pipeline...")
    print(f"Query: {query}")
    print(f"Model: {model_name}")
    
    # Check if API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        return {"error": "OPENAI_API_KEY environment variable not set. Please set it in your .env file."}
    
    # Initialize the same embeddings model used for creating the vector store
    embeddings = OpenAIEmbeddings(
        openai_api_key=api_key,
        model="text-embedding-ada-002"
    )
    
    # Load the FAISS vector store
    print("Loading vector store...")
    try:
        vector_store = FAISS.load_local(
            db_path, 
            embeddings,
            allow_dangerous_deserialization=True  # Required for loading FAISS indices
        )
        print(f"✅ Vector store loaded successfully from {db_path}")
    except Exception as e:
        print(f"❌ Error loading vector store: {e}")
        return {"error": f"Failed to load vector store: {e}"}
    
    # Initialize OpenAI Chat model
    print("Initializing OpenAI model...")
    try:
        llm = ChatOpenAI(
            model_name=model_name,
            temperature=0,  # Low temperature for consistent, factual responses
            openai_api_key=api_key
        )
        print(f"✅ OpenAI model '{model_name}' initialized")
    except Exception as e:
        print(f"❌ Error initializing OpenAI: {e}")
        return {"error": f"Failed to initialize OpenAI: {e}"}
    
    # Create a powerful prompt template for hydrostatic table queries
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are an expert marine engineer specializing in ship hydrostatic calculations and stability analysis. 

Your task is to provide precise, accurate answers based ONLY on the hydrostatic table data provided in the context below.

IMPORTANT INSTRUCTIONS:
1. Use ONLY the information from the provided hydrostatic tables context
2. If the specific information is not in the context, clearly state "The requested information is not available in the provided hydrostatic tables"
3. When providing numerical values, include appropriate units (meters, tonnes, degrees, etc.)
4. For calculations or interpolations, explain your reasoning step-by-step
5. Do not make assumptions or add information not present in the tables
6. Be specific about draft conditions, displacement values, and stability parameters
7. If multiple data points are relevant, present them clearly and organized

Context from Hydrostatic Tables:
{context}"""),
        ("human", "{input}")
    ])
    
    # Create the document processing chain
    print("Building RAG chain...")
    try:
        # Create the stuff documents chain (combines retrieved docs with LLM)
        document_chain = create_stuff_documents_chain(llm, prompt_template)
        
        # Create retriever from vector store
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}  # Retrieve top 5 most relevant chunks
        )
        
        # Create the full retrieval chain
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        print("✅ RAG chain built successfully")
        
    except Exception as e:
        print(f"❌ Error building RAG chain: {e}")
        return {"error": f"Failed to build RAG chain: {e}"}
    
    # Execute the RAG pipeline
    print("Executing RAG query...")
    try:
        response = retrieval_chain.invoke({"input": query})
        print("✅ RAG query executed successfully")
        return response
    except Exception as e:
        print(f"❌ Error executing RAG query: {e}")
        return {"error": f"Failed to execute RAG query: {e}"}


def main():
    """Main execution function with interactive query interface."""
    print("=== RAG Pipeline - Hydrostatic Tables Query System ===\n")
    
    # Check if .env file exists
    if not os.path.exists(".env"):
        print("❌ Error: .env file not found")
        print("Please create a .env file with your OpenAI API key:")
        print("OPENAI_API_KEY=your_actual_api_key_here")
        return
    
    # Check if vector store exists
    db_path = "faiss_index"
    if not os.path.exists(db_path):
        print(f"❌ Error: Vector store not found at '{db_path}'")
        print("Please run 'python vector_db.py' first to create the vector store.")
        return
    
    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        print("❌ Error: OpenAI API key not properly set in .env file")
        print("Please edit your .env file and add your actual OpenAI API key")
        print("Get your API key from: https://platform.openai.com/api-keys")
        return
    
    print("🚢 Hydrostatic Tables RAG System Ready!")
    print("Ask questions about:")
    print("  • Draft and displacement relationships")
    print("  • Longitudinal Center of Gravity (LCG) values")
    print("  • Vertical Center of Gravity (VCG) values")
    print("  • Trim and heel characteristics")
    print("  • Stability parameters (GM, KM, KB)")
    print("  • Ballast conditions")
    print("\nType 'quit' to exit.\n")
    
    # Interactive query loop
    while True:
        try:
            # Get user query
            query = input("🔍 Enter your question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 🚢")
                break
            
            if not query:
                print("Please enter a question.")
                continue
            
            print("\n" + "="*60)
            
            # Execute RAG pipeline
            result = answer_question_from_rag(query, db_path)
            
            if "error" in result:
                print(f"❌ Error: {result['error']}")
            else:
                # Display the answer
                print(f"\n📋 ANSWER:")
                print(f"{result.get('answer', 'No answer generated')}")
                
                # Display source information
                if 'context' in result:
                    print(f"\n📚 SOURCES (Top retrieved chunks):")
                    for i, doc in enumerate(result['context'], 1):
                        content = doc.page_content if isinstance(doc, Document) else str(doc)
                        print(f"  {i}. {content[:100]}{'...' if len(content) > 100 else ''}")
            
            print("="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 🚢")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            continue


def test_connection():
    """Test OpenAI API connection."""
    print("Testing OpenAI API connection...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        print("❌ API key not set properly")
        return False
    
    try:
        from langchain.llms import OpenAI
        llm = OpenAI(openai_api_key=api_key, max_tokens=10)
        response = llm.invoke("test")
        print("✅ OpenAI API connection successful")
        return True
    except Exception as e:
        print(f"❌ OpenAI API connection failed: {e}")
        return False


if __name__ == "__main__":
    # Uncomment the line below to test API connection first
    # test_connection()
    
    main()