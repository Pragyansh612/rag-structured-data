"""
RAG Structured Data Ingestion and Chunking
Processes hydrostatic tables from PDF documents for RAG system
"""

import re
import os
from typing import List, Dict, Any, Optional, Tuple
from pypdf import PdfReader


def load_tables_from_pdf(pdf_path: str) -> List[List[List[str]]]:
    """
    Load and extract table data from PDF file using pypdf.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        List[List[List[str]]]: List of tables, each table is a list of rows,
                              each row is a list of cell values
    """
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return []
    
    try:
        # Read PDF using pypdf
        reader = PdfReader(pdf_path)
        full_text = ""
        
        # Extract text from all pages
        for page in reader.pages:
            full_text += page.extract_text() + "\n"
        
        print(f"Successfully extracted text from {len(reader.pages)} pages")
        
        # Parse tables from the extracted text
        tables = parse_hydrostatic_tables(full_text)
        
        print(f"Found {len(tables)} tables in the document")
        return tables
        
    except Exception as e:
        print(f"Error reading PDF: {str(e)}")
        return []


def parse_hydrostatic_tables(text: str) -> List[List[List[str]]]:
    """
    Parse hydrostatic tables from extracted PDF text.
    
    Args:
        text (str): Raw text extracted from PDF
        
    Returns:
        List[List[List[str]]]: Parsed tables
    """
    tables = []
    lines = text.split('\n')
    
    # Look for table patterns - hydrostatic tables typically have headers like:
    # Draft, Displacement, LCG, VCG, etc.
    table_indicators = [
        r'draft|displacement|lcg|vcg|trim|heel',
        r'table|hydrostatic',
        r'meters|tonnes|degrees'
    ]
    
    current_table = []
    in_table = False
    header_found = False
    
    for i, line in enumerate(lines):
        line = line.strip()
        
        # Skip empty lines
        if not line:
            if in_table and current_table:
                # End of table detected
                if len(current_table) > 2:  # Ensure we have header + data
                    tables.append(current_table)
                current_table = []
                in_table = False
                header_found = False
            continue
        
        # Check if line contains table indicators
        line_lower = line.lower()
        is_table_line = any(re.search(pattern, line_lower) for pattern in table_indicators)
        
        # Check if line looks like tabular data (contains numbers and spaces)
        has_numbers = bool(re.search(r'\d+\.?\d*', line))
        has_multiple_columns = len(line.split()) > 3
        
        if is_table_line or (has_numbers and has_multiple_columns):
            if not in_table:
                in_table = True
                header_found = is_table_line
            
            # Parse the line into columns
            # Split by multiple spaces or tabs
            columns = re.split(r'\s{2,}|\t+', line)
            columns = [col.strip() for col in columns if col.strip()]
            
            if len(columns) >= 2:  # At least 2 columns for a valid table row
                current_table.append(columns)
    
    # Add the last table if exists
    if current_table and len(current_table) > 2:
        tables.append(current_table)
    
    # Post-process tables to clean and standardize
    processed_tables = []
    for table in tables:
        if len(table) >= 3:  # Must have header + at least 2 data rows
            processed_table = clean_table_data(table)
            if processed_table:
                processed_tables.append(processed_table)
    
    return processed_tables


def clean_table_data(table: List[List[str]]) -> Optional[List[List[str]]]:
    """
    Clean and standardize table data.
    
    Args:
        table (List[List[str]]): Raw table data
        
    Returns:
        Optional[List[List[str]]]: Cleaned table data or None if invalid
    """
    if not table:
        return None
    
    # Find the most common number of columns
    column_counts = {}
    for row in table:
        count = len(row)
        column_counts[count] = column_counts.get(count, 0) + 1
    
    most_common_cols = max(column_counts.keys(), key=lambda k: column_counts[k])
    
    # Filter and pad rows to match most common column count
    cleaned_table = []
    for row in table:
        if len(row) >= most_common_cols - 1:  # Allow some flexibility
            # Pad with empty strings if needed
            while len(row) < most_common_cols:
                row.append("")
            # Truncate if too long
            row = row[:most_common_cols]
            cleaned_table.append(row)
    
    return cleaned_table if len(cleaned_table) >= 3 else None


def chunk_table_by_row(table_data: List[List[str]]) -> List[str]:
    """
    Convert table data into text chunks, one chunk per row with flattened headers.
    
    Args:
        table_data (List[List[str]]): Table as list of rows (list of strings)
        
    Returns:
        List[str]: List of text chunks, one per data row
    """
    if not table_data or len(table_data) < 2:
        return []
    
    chunks = []
    
    # Assume first row(s) are headers
    headers = table_data[0]
    
    # Check if second row might also be headers (sub-headers)
    sub_headers = None
    data_start_idx = 1
    
    if len(table_data) > 2:
        # Simple heuristic: if second row has no numbers, it might be sub-headers
        second_row = table_data[1]
        has_numbers = any(re.search(r'\d', cell) for cell in second_row)
        
        if not has_numbers and len(second_row) == len(headers):
            sub_headers = second_row
            data_start_idx = 2
    
    # Create combined headers
    combined_headers = []
    for i, header in enumerate(headers):
        if sub_headers and i < len(sub_headers) and sub_headers[i]:
            combined_header = f"{header} {sub_headers[i]}".strip()
        else:
            combined_header = header.strip()
        combined_headers.append(combined_header)
    
    # Process data rows
    for row_idx in range(data_start_idx, len(table_data)):
        row = table_data[row_idx]
        
        # Skip rows that appear to be continued headers or separators
        if not any(re.search(r'\d', cell) for cell in row):
            continue
        
        # Create chunk text by combining headers with values
        chunk_parts = []
        for i, value in enumerate(row):
            if i < len(combined_headers) and value.strip():
                header = combined_headers[i]
                chunk_parts.append(f"{header}: {value.strip()}")
        
        if chunk_parts:
            chunk_text = " | ".join(chunk_parts)
            chunks.append(chunk_text)
    
    return chunks


def main():
    """Main execution function."""
    print("=== RAG Structured Data Ingestion and Chunking ===\n")
    
    # Specify the path to the hydrostatic tables PDF
    pdf_path = "G-12 BH424-100-006 HYDROSTATIC TABLES.pdf"
    
    print(f"Processing PDF: {pdf_path}")
    
    # Load tables from PDF
    tables = load_tables_from_pdf(pdf_path)
    
    if not tables:
        print("No tables found or error occurred during PDF processing.")
        print("\nTroubleshooting tips:")
        print("1. Ensure the PDF file exists in the current directory")
        print("2. Check if the PDF is readable and not corrupted")
        print("3. Verify the PDF contains hydrostatic table data")
        return
    
    # Process each table and create chunks
    all_chunks = []
    
    print(f"\nProcessing {len(tables)} tables...\n")
    
    for i, table in enumerate(tables):
        print(f"Table {i+1}: {len(table)} rows, {len(table[0]) if table else 0} columns")
        
        # Preview first few rows of each table
        if table:
            print("  Sample rows:")
            for j, row in enumerate(table[:3]):
                print(f"    Row {j+1}: {row[:5]}{'...' if len(row) > 5 else ''}")
        
        # Chunk the table
        chunks = chunk_table_by_row(table)
        all_chunks.extend(chunks)
        print(f"  Generated {len(chunks)} chunks from this table\n")
    
    # Summary
    print("=== SUMMARY ===")
    print(f"Total tables found: {len(tables)}")
    print(f"Total text chunks created: {len(all_chunks)}")
    
    if all_chunks:
        print(f"\nSample chunks:")
        for i, chunk in enumerate(all_chunks[:3]):
            print(f"  Chunk {i+1}: {chunk[:100]}{'...' if len(chunk) > 100 else ''}")
        
        print(f"\nIngestion and chunking completed successfully!")
        print("Next steps: Use these chunks to build your RAG system vector store.")
    else:
        print("\nWarning: No chunks were created. Please check your PDF file and table structure.")


if __name__ == "__main__":
    main()