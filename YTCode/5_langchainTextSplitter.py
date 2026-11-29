from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter

teslaText = """

Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly.
"""

# Splitter 1 - No chunk size limit
# splitter = CharacterTextSplitter(
#     separator="\n\n"
# )

# # Splitter 2 - Chunk size is 100 and no overalp
# splitter = CharacterTextSplitter(
#     separator="\n\n",
#     chunk_size = 100, 
#     chunk_overlap = 0
# )

# splitter 3 - Chunk size is 10 and no overlap
splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size = 10, 
    chunk_overlap = 0
)

chunks = splitter.split_text(teslaText)
for i, chunk in enumerate(chunks):
    print(f"chunk: {i} and chunkSize: {len(chunk)} chars")
    print("ChunkText = ", chunk)
    print("=" * 50)


# # Example 2
# recursiveSplitter = RecursiveCharacterTextSplitter(
#     separators=["\n\n", "\n", ". ", " ", ""],
#     chunk_size = 100,
#     # chunk_overlap = 0 # this needs to be less than the chunk size. Due to this commented line will fail as by default it is 200 which is greater
#     # than the chunk_size which is 100 in this case.
# )

# chunks = recursiveSplitter.split_text(teslaText)
# for i, chunk in enumerate(chunks):
#     print(f"chunk: {i} and chunkSize: {len(chunk)} chars")
#     print("ChunkText = ", chunk)
#     print("=" * 50)
