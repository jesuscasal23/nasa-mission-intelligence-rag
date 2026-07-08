import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)
    # Any directory whose name starts with "chroma" is treated as a ChromaDB store
    chroma_dirs = [d for d in current_dir.iterdir()
                   if d.is_dir() and d.name.startswith("chroma")]

    # TODO: Loop through each discovered directory
    for chroma_dir in chroma_dirs:
        # TODO: Wrap connection attempt in try-except block for error handling
        try:
            # TODO: Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False)
            )
            collections = client.list_collections()
            
            # TODO: Retrieve list of available collections from the database
            # TODO: Loop through each collection found
            for collection in collections:
                # TODO: Create unique identifier key combining directory and collection names
                key = f"{chroma_dir.name}::{collection.name}"
                try:
                    count = collection.count()
                except Exception:
                    count = "?"
                # TODO: Add collection information to backends dictionary
                # TODO: Build information dictionary containing:
                    # TODO: Store directory path as string
                    # TODO: Store collection name
                    # TODO: Create user-friendly display name
                    # TODO: Get document count with fallback for unsupported operations
                backends[key] = {
                    "directory": str(chroma_dir),
                    "collection_name": collection.name,
                    "display_name": f"{chroma_dir.name} / {collection.name} ({count} chunks)",
                }
        # TODO: Handle connection or access errors gracefully
            # TODO: Create fallback entry for inaccessible directories
            # TODO: Include error information in display name with truncation
            # TODO: Set appropriate fallback values for missing information
        except Exception as e:
            backends[chroma_dir.name] = {
                "directory": str(chroma_dir),
                "collection_name": "unknown",
                "display_name": f"{chroma_dir.name} (error: {str(e)[:50]})",
            }
    # TODO: Return complete backends dictionary with all discovered collections
    return backends
        


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    # TODO: Create a chomadb persistentclient
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_collection(name=collection_name)
    # TODO: Return the collection with the collection_name
    return collection, True, None

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    # TODO: Initialize filter variable to None (represents no filtering)
    where_filter = None
    # TODO: Check if filter parameter exists and is not set to "all" or equivalent
    if mission_filter and mission_filter.lower() != "all":
        # TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs
        where_filter = {"mission": mission_filter}

    # TODO: Execute database query with the following parameters:
        # TODO: Pass search query in the required format
        # TODO: Set maximum number of results to return
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )

    # TODO: Return query results to caller
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    # TODO: Initialize list with header text for context section
    context_parts = ["Relevant NASA mission documents:"]
    seen = set()
        
    # TODO: Loop through paired documents and their metadata using enumeration
    for i, (doc, metadata) in enumerate(zip(documents, metadatas)):
        # Results arrive sorted by similarity; skip duplicate snippets
        fingerprint = doc.strip()[:200]
        if fingerprint in seen:
            continue
        seen.add(fingerprint)

        # TODO: Extract mission information from metadata with fallback value
        mission = metadata.get("mission", "unknown")
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        mission = mission.replace("_", " ").title()
        # TODO: Extract source information from metadata with fallback value  
        source = metadata.get("source", "unknown source")
        # TODO: Extract category information from metadata with fallback value
        category = metadata.get("document_category", "document")
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        category = category.replace("_", " ").title()

        # TODO: Create formatted source header with index number and extracted information
        header = f"\n--- Source {i + 1}: {mission} | {source} | {category} ---"
        # TODO: Add source header to context parts list
        context_parts.append(header)

        # TODO: Check document length and truncate if necessary
        max_chars = 1500
        if len(doc) > max_chars:
        # TODO: Add truncated or full document content to context parts list
            context_parts.append(doc[:max_chars] + " [...truncated]")
        else:
            context_parts.append(doc)

    # TODO: Join all context parts with newlines and return formatted string
    return "\n".join(context_parts)