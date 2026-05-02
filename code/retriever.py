from rank_bm25 import BM25Okapi
import numpy as np

class KeywordRetriever:
    def __init__(self, chunks):
        print("Initializing Strict BM25 Keyword Retriever...")
        self.chunks = chunks
        
        # Build the BM25 Index (For exact keyword and context matching)
        tokenized_corpus = [doc.page_content.lower().split() for doc in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("Search Index built successfully!")

    def search(self, query, company_filter, top_k=3):
        """
        Searches the corpus but strictly restricts results to the specific company namespace.
        """
        print(f"Searching for: '{query}' in {company_filter} docs...")
        
        # 1. Filter chunks by company metadata BEFORE searching
        valid_chunks = [
            doc for doc in self.chunks 
            if doc.metadata.get('company', '').lower() == company_filter.lower()
        ]
        
        if not valid_chunks:
            print(f"No documents found for company: {company_filter}")
            return []

        # 2. Tokenize the query
        tokenized_query = query.lower().split()
        
        # 3. Create a mini-BM25 just for the filtered company to ensure strict isolation
        local_tokenized_corpus = [doc.page_content.lower().split() for doc in valid_chunks]
        local_bm25 = BM25Okapi(local_tokenized_corpus)
        
        # 4. Score and rank the results
        bm25_scores = local_bm25.get_scores(tokenized_query)
        top_indices = np.argsort(bm25_scores)[::-1][:top_k]
        
        results = [valid_chunks[i] for i in top_indices if bm25_scores[i] > 0]
        
        return results