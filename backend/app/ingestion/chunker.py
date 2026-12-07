"""
app/ingestion/chunker.py — Custom chunking strategies.
"""
from abc import ABC, abstractmethod

import tiktoken


class ChunkingStrategy(ABC):
    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split raw text into manageable chunks."""
        pass


class RecursiveChunkingStrategy(ChunkingStrategy):
    """
    Recursively splits text using a hierarchy of separators until
    chunks fit within the target token size.
    """
    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        separators: list[str] | None = None,
        encoding_name: str = "cl100k_base",
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Default separators: double newline (paragraphs), single newline, sentence end, space, char
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
        
        # Load the tokenizer once during init
        self._encoder = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Accurately count tokens for the given text."""
        return len(self._encoder.encode(text))

    def split_text(self, text: str) -> list[str]:
        """Main entry point for chunking."""
        if not text.strip():
            return []
        return self._recursive_split(text, self.separators)

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """
        The core recursive splitting logic.
        """
        # 1. Base case: If the text is small enough, it's a single chunk!
        if self.count_tokens(text) <= self.chunk_size:
            return [text]

        # 2. Find the best separator to use
        separator = separators[-1]  # fallback to character-by-character
        new_separators: list[str] = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        # 3. Perform the actual split
        splits = _split_by_separator(text, separator)

        # 4. Recursively process the splits
        good_splits = []
        for s in splits:
            if self.count_tokens(s) <= self.chunk_size:
                good_splits.append(s)
            else:
                if new_separators:
                    good_splits.extend(self._recursive_split(s, new_separators))
                else:
                    # Force split by tokens, since we ran out of separators
                    tokens = self._encoder.encode(s)
                    st = 0
                    while st < len(tokens):
                        end = min(st + self.chunk_size, len(tokens))
                        chunk_tokens = tokens[st:end]
                        good_splits.append(self._encoder.decode(chunk_tokens))
                        # Advance `st`, stepping back by chunk_overlap
                        st = end - self.chunk_overlap
                        
                        # Prevent infinite loop if overlap >= chunk_size
                        if st <= 0 or self.chunk_size <= self.chunk_overlap:
                            st = end
        return self._merge_splits(good_splits, separator)

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """
        Takes a list of small splits and groups them into chunks.
        Ensures that chunks don't exceed self.chunk_size and applies self.chunk_overlap.
        """
        final_chunks: list[str] = []
        current_chunk: list[str] = []
        current_length = 0

        for split in splits:
            split_len = self.count_tokens(split)

            if current_length + split_len > self.chunk_size and current_chunk:
                # 1. Finalize the current chunk
                final_chunks.append(separator.join(current_chunk))
                
                # 2. Backtrack to build the overlap for the next chunk
                overlap_chunk: list[str] = []
                overlap_length = 0
                
                # Walk backward through the finalized chunk's pieces
                for past_split in reversed(current_chunk):
                    past_len = self.count_tokens(past_split)
                    
                    # Stop if adding this piece would exceed our allowed overlap
                    if overlap_length + past_len > self.chunk_overlap:
                        break
                        
                    # Insert at index 0 because we are walking backward
                    overlap_chunk.insert(0, past_split)
                    overlap_length += past_len
                    
                current_chunk = overlap_chunk
                current_length = overlap_length
            
            current_chunk.append(split)
            current_length += split_len

        if current_chunk:
            final_chunks.append(separator.join(current_chunk))

        return final_chunks


def _split_by_separator(text: str, separator: str) -> list[str]:
    """Helper to split text while keeping the separator."""
    if separator == "":
        return list(text)
    
    # We want to keep the separator attached to the text piece so we don't lose formatting
    parts = text.split(separator)
    return [part + separator for part in parts[:-1]] + [parts[-1]]