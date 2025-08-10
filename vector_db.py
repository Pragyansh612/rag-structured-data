import os
from typing import List
from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from ingest_and_chunk import load_tables_from_pdf, chunk_table_by_row

# Load environment variables
load_dotenv()


def create_vector_store(chunks: List[str], db_path: str) -> None:
    """
    Create a FAISS vector store from text chunks and save it locally.
    
    Args:
        chunks (List[str]): List of text chunks to vectorize
        db_path (str): Path where to save the vector store
    """
    print(f"Creating vector store from {len(chunks)} text chunks...")
    
    # Check if OpenAI API key is available
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        print("❌ Error: OpenAI API key not found or not set properly.")
        print("Please edit your .env file and add your actual OpenAI API key.")
        return
    
    # Initialize OpenAI embeddings
    embeddings = OpenAIEmbeddings(
        openai_api_key=api_key,
        model="text-embedding-ada-002",
        chunk_size=1000
    )
    
    print("Initializing embeddings model: OpenAI text-embedding-ada-002")
    
    # Create FAISS vector store from text chunks
    print("Generating embeddings and building FAISS index...")
    try:
        vector_store = FAISS.from_texts(
            texts=chunks,
            embedding=embeddings,
            metadatas=[{"source": f"chunk_{i}", "chunk_id": i} for i in range(len(chunks))]
        )
        
        # Save the vector store locally
        print(f"Saving vector store to: {db_path}")
        vector_store.save_local(db_path)
        
        print(f"✅ Vector store successfully created and saved!")
        print(f"   - Total chunks processed: {len(chunks)}")
        print(f"   - Embedding dimension: 1536 (OpenAI ada-002)")
        print(f"   - Storage location: {db_path}")
        
    except Exception as e:
        print(f"❌ Error creating vector store: {e}")
        if "rate_limit" in str(e).lower():
            print("💡 Tip: You may have hit OpenAI rate limits. Wait a moment and try again.")
        elif "api_key" in str(e).lower():
            print("💡 Tip: Check your OpenAI API key in the .env file.")


def create_env_file():
    """Create a sample .env file if it doesn't exist."""
    env_file = ".env"
    if not os.path.exists(env_file):
        with open(env_file, 'w') as f:
            f.write("# OpenAI API Configuration\n")
            f.write("OPENAI_API_KEY=your_openai_api_key_here\n")
            f.write("\n# Replace 'your_openai_api_key_here' with your actual OpenAI API key\n")
            f.write("# Get your API key from: https://platform.openai.com/api-keys\n")
        print(f"Created {env_file} file. Please add your OpenAI API key.")
        return False
    return True


def main():
    """Main execution function using PDF data from ingest_and_chunk.py."""
    print("=== Vector Database Creation (OpenAI Embeddings) ===\n")
    
    # Check and create .env file if needed
    if not create_env_file():
        print("Please edit the .env file with your OpenAI API key, then run the script again.")
        return
    
    # Load chunks from PDF using ingest_and_chunk.py
    pdf_path = "G-12 BH424-100-006 HYDROSTATIC TABLES.pdf"
    
    print(f"Processing PDF: {pdf_path}")
    
    # Load tables from PDF
    tables = load_tables_from_pdf(pdf_path)
    
    if not tables:
        print("❌ No tables found or error occurred during PDF processing.")
        print("\nFalling back to sample data for demonstration...")
        
        # Fallback sample data
        chunks_to_use = [
            "Draft: 2.5 m | Displacement: 1250.7 tonnes | LCG: 45.2 m | VCG: 8.1 m | Trim: 0.15 m",
            "Draft: 3.0 m | Displacement: 1520.3 tonnes | LCG: 44.8 m | VCG: 8.3 m | Trim: 0.18 m",
            "Draft: 3.5 m | Displacement: 1845.9 tonnes | LCG: 44.5 m | VCG: 8.5 m | Trim: 0.22 m",
            "Draft: 4.0 m | Displacement: 2210.4 tonnes | LCG: 44.2 m | VCG: 8.7 m | Trim: 0.25 m",
            "Draft: 4.5 m | Displacement: 2615.8 tonnes | LCG: 43.9 m | VCG: 8.9 m | Trim: 0.28 m",
            "Draft: 5.0 m | Displacement: 3062.1 tonnes | LCG: 43.6 m | VCG: 9.1 m | Trim: 0.31 m",
            "Draft: 5.5 m | Displacement: 3549.3 tonnes | LCG: 43.3 m | VCG: 9.3 m | Trim: 0.34 m",
            "Draft: 6.0 m | Displacement: 4077.4 tonnes | LCG: 43.0 m | VCG: 9.5 m | Trim: 0.37 m",
            "Heel Angle: 0° | GM: 2.15 m | KM: 11.65 m | KB: 3.2 m | Free Surface: 0.05 m",
            "Heel Angle: 5° | GM: 2.08 m | KM: 11.58 m | KB: 3.3 m | Free Surface: 0.07 m",
            "Heel Angle: 10° | GM: 1.95 m | KM: 11.45 m | KB: 3.4 m | Free Surface: 0.12 m",
            "Heel Angle: 15° | GM: 1.75 m | KM: 11.25 m | KB: 3.5 m | Free Surface: 0.18 m",
            "Ballast Condition: Empty | Draft: 2.8 m | Displacement: 1380.5 tonnes | Trim: 0.05 m",
            "Ballast Condition: 25% | Draft: 3.2 m | Displacement: 1650.2 tonnes | Trim: 0.12 m",
            "Ballast Condition: 50% | Draft: 3.8 m | Displacement: 2050.8 tonnes | Trim: 0.18 m",
            "Ballast Condition: 75% | Draft: 4.4 m | Displacement: 2480.4 tonnes | Trim: 0.24 m",
            "Ballast Condition: Full | Draft: 5.0 m | Displacement: 2920.1 tonnes | Trim: 0.30 m"
        ]
    else:
        # Process tables and create chunks
        all_chunks = []
        print(f"\nProcessing {len(tables)} tables from PDF...")
        
        for i, table in enumerate(tables):
            print(f"Table {i+1}: {len(table)} rows, {len(table[0]) if table else 0} columns")
            chunks = chunk_table_by_row(table)
            all_chunks.extend(chunks)
            print(f"  Generated {len(chunks)} chunks from this table")
        
        chunks_to_use = all_chunks
        print(f"\nTotal chunks created from PDF: {len(chunks_to_use)}")
    
    if not chunks_to_use:
        print("❌ No chunks available for vectorization.")
        return
    
    # Define path for saving the vector store
    db_path = "faiss_index"
    
    # Create and save the vector store
    create_vector_store(chunks_to_use, db_path)
    
    # Verify the vector store was created
    if os.path.exists(db_path):
        files_created = os.listdir(db_path)
        print(f"\n✅ Vector store files created: {files_created}")
        print(f"\nNext step: Run 'streamlit run app.py' to start the chat interface!")
    else:
        print(f"\n❌ Error: Vector store directory {db_path} not found")


if __name__ == "__main__":
    main()