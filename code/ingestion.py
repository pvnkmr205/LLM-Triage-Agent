import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Go up one level to find the data folder from the code folder
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

def load_and_chunk_corpus():
    print("Starting data ingestion...")
    documents = []
    
    # We define the three ecosystems based on the folder structure
    companies = ['hackerrank', 'claude', 'visa']
    
    for company in companies:
        company_path = os.path.join(DATA_DIR, company)
        if not os.path.exists(company_path):
            print(f"Warning: Path missing for {company}")
            continue
            
        # Walk through all files in the company's folder
        for root, _, files in os.walk(company_path):
            for file in files:
                if file.endswith(('.txt', '.md', '.csv')):  # Adjust extensions if necessary
                    file_path = os.path.join(root, file)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            text = f.read()
                            
                            # Create a Document with crucial metadata for routing
                            doc = Document(
                                page_content=text,
                                metadata={
                                    "company": company.capitalize(), 
                                    "source_file": file
                                }
                            )
                            documents.append(doc)
                    except Exception as e:
                        print(f"Failed to read {file_path}: {e}")

    print(f"Loaded {len(documents)} raw files. Now chunking...")

    # We use overlapping chunks to maintain context across paragraphs
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunked_docs = text_splitter.split_documents(documents)
    print(f"Created {len(chunked_docs)} searchable chunks.")
    
    return chunked_docs

if __name__ == "__main__":
    # Test the pipeline
    chunks = load_and_chunk_corpus()
    if chunks:
        print("\n--- SAMPLE CHUNK ---")
        print(f"Metadata: {chunks[0].metadata}")
        print(f"Content: {chunks[0].page_content[:200]}...")