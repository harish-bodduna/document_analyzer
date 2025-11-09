# import nltk
# try:
#     nltk.data.find('tokenizers/punkt')
# except LookupError:
#     nltk.download('punkt')
# from nltk.tokenize import sent_tokenize
# import numpy as np
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity
# import faiss
# from .models import EmbeddingModelsPipeline


# class SemanticChunkRetriever:
#     def __init__(self):
#         self.model_suite = EmbeddingModelsPipeline()
#         self.index = None  # Initialize index as None

#     def initialize_faiss(self, initial_data):
#         try:
#             # Encode the initial data
#             initial_embeddings = self.model_suite.embedding_model.encode(initial_data)
            
#             # Get the embedding dimension from the encoded data
#             embedding_dim = initial_embeddings.shape[1]
            
#             # Initialize the FAISS index with the determined dimension
#             self.index = faiss.IndexFlatL2(embedding_dim)
            
#             # Add the initial embeddings to the index
#             self.index.add(np.array(initial_embeddings).astype('float32'))
            
#             print(f"Initialized FAISS index with dimension: {embedding_dim}")
#             print(f"Added {len(initial_data)} initial embeddings to the index")
#         except Exception as e:
#             print(f"Error initializing FAISS index: {str(e)}")
#             raise

#     def semantic_chunking(self, document, threshold=0.7, max_chunk_size=500):
#         print("Semantic Chunking")
#         sentences = sent_tokenize(document)
#         print("Done with Sentence tokenization")
#         embeddings = self.model_suite.embedding_model.encode(sentences)
#         print("Embedding Sentences")
#         chunks = []
#         current_chunk = sentences[0]

#         for i in range(1, len(sentences)):
#             # print("In Loop")
#             similarity = cosine_similarity([embeddings[i - 1]], [embeddings[i]])[0][0]
#             if (
#                 similarity < threshold
#                 or len(current_chunk) + len(sentences[i]) > max_chunk_size
#             ):
#                 chunks.append(current_chunk)
#                 current_chunk = sentences[i]
#             else:
#                 current_chunk += " " + sentences[i]

#         chunks.append(current_chunk)
#         # print(f"Chunks :: {chunks}")
#         return chunks

#     def process_document(self, document):
#         print("Processing Doc")
#         self.chunks = self.semantic_chunking(document)
#         self.chunk_embeddings = self.model_suite.embedding_model.encode(self.chunks)
#         print("Done with Chunk Embeddings")
#         if self.index is None:
#             self.initialize_faiss(self.chunks)
#         else:
#             # Add new embeddings to existing index
#             self.index.add(np.array(self.chunk_embeddings).astype("float32"))
#         print("Added to Index")

#     def rewrite_query(self, query):
#         rewritten = self.model_suite.query_rewriter(
#             query, max_length=50, min_length=10, do_sample=False
#         )
#         return rewritten[0]["generated_text"]

#     def initial_filtering(self, query):
#         vectorizer = TfidfVectorizer()
#         tfidf_matrix = vectorizer.fit_transform(self.chunks)
#         query_vec = vectorizer.transform([query])
#         similarities = cosine_similarity(query_vec, tfidf_matrix)[0]

#         filtered_chunks = []
#         for i, sim in enumerate(similarities):
#             if sim > 0.1:  # Adjust threshold as needed
#                 filtered_chunks.append((self.chunks[i], sim))

#         return sorted(filtered_chunks, key=lambda x: x[1], reverse=True)

#     def advanced_scoring(self, query, chunks):
#         scores = []
#         for chunk in chunks:
#             result = self.model_suite.scorer(f"Query: {query} Chunk: {chunk}")
#             score = (
#                 result[0]["score"]
#                 if result[0]["label"] == "POSITIVE"
#                 else 1 - result[0]["score"]
#             )
#             scores.append(score)
#         return scores

#     def set_dynamic_threshold(self, scores):
#         return np.mean(scores)

#     def process_query(self, query):
#         # rewritten_query = self.rewrite_query(query)
#         filtered_chunks = self.initial_filtering(query)
#         scores = self.advanced_scoring(query, filtered_chunks)
#         threshold = self.set_dynamic_threshold(scores)

#         relevant_chunks = []
#         for (chunk, _), score in zip(filtered_chunks, scores):
#             if score > threshold:
#                 relevant_chunks.append((chunk, score))

#         return sorted(relevant_chunks, key=lambda x: x[1], reverse=True)

#     def process_give_queries(self, document, provided_queries):
#         print("1")
#         self.process_document(document)  # Process document once
#         print("2")
#         results = []
#         for query in provided_queries:
#             result = self.process_query(query)
#             print("3 - IN Loop")
#             results.append({"query": query, "results": result})
#         return results
