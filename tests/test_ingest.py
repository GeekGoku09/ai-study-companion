import os
import unittest
import tiktoken
from unittest.mock import MagicMock, patch
from pypdf.errors import PdfReadError
from src.ingest import extract_text_from_pdf, ingest_pdf, semantic_chunking
from src.schemas import DocumentChunk
from pypdf.errors import PdfReadError


class TestIngest(unittest.TestCase):
    @patch("src.ingest.PdfReader")
    @patch("os.path.exists")
    def test_extract_text_from_pdf(self, mock_exists, mock_pdf_reader):
        mock_exists.return_value = True

        mock_page = MagicMock()
        mock_page.extract_text.return_value = (
            "This is a long test paragraph that should exceed the fifty character threshold for ingestion. " * 2
            + "\n\n"
            + "This is another long paragraph that also exceeds the threshold to ensure it is not skipped." * 2
        )

        mock_reader_instance = mock_pdf_reader.return_value
        mock_reader_instance.is_encrypted = False
        mock_reader_instance.pages = [mock_page]

        chunks = extract_text_from_pdf("dummy.pdf")

        self.assertEqual(len(chunks), 2)
        self.assertIn("long test paragraph", chunks[0].content)
        self.assertIn("another long paragraph", chunks[1].content)

    def test_extract_text_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            extract_text_from_pdf("definitely_non_existent.pdf")

    @patch("src.ingest.PdfReader")
    @patch("os.path.exists")
    def test_extract_text_encrypted_failure(self, mock_exists, mock_pdf_reader):
        mock_exists.return_value = True
        mock_reader = mock_pdf_reader.return_value
        mock_reader.is_encrypted = True
        mock_reader.decrypt.return_value = 0  # Failed decrypt

        with self.assertRaises(PdfReadError):
            extract_text_from_pdf("encrypted.pdf")

    def test_semantic_chunking(self):
        # Each chunk is ~30 tokens (less than max_tokens=100)
        chunks = [
            DocumentChunk(content="Para 1" * 50, metadata={"page": 1}),
            DocumentChunk(content="Para 2" * 50, metadata={"page": 1}),
            DocumentChunk(content="Para 3" * 50, metadata={"page": 2}),
        ]

        refined = semantic_chunking(chunks, max_tokens=50)
        self.assertEqual(len(refined), 3)

        refined_large = semantic_chunking(chunks, max_tokens=1000)
        self.assertEqual(len(refined_large), 2)
        self.assertIn("Para 1", refined_large[0].content)
        self.assertIn("Para 2", refined_large[0].content)

    def test_semantic_chunking_oversized_paragraph(self):
        # Test sub-chunking of paragraphs larger than max_tokens
        chunks = [
            DocumentChunk(content="This is a long sentence with lots of words repeating. " * 30, metadata={"page": 1}),
        ]
        refined = semantic_chunking(chunks, max_tokens=50)
        self.assertGreater(len(refined), 1)
        for r in refined:
            self.assertEqual(r.metadata["page"], 1)
            self.assertIn("sub_chunk", r.metadata)

    def test_semantic_chunking_splits_oversized_paragraph(self):
        huge_text = "Detailed engineering concept explanation. " * 200
        oversized_chunk = DocumentChunk(content=huge_text, metadata={"page": 1, "chunk_id": "p1_c0"})

        refined = semantic_chunking([oversized_chunk], max_tokens=100)
        self.assertGreater(len(refined), 1)
        encoding = tiktoken.get_encoding("cl100k_base")
        for index, chunk in enumerate(refined, start=1):
            self.assertEqual(chunk.metadata["page"], 1)
            self.assertEqual(chunk.metadata["sub_chunk"], index)
            self.assertLessEqual(len(encoding.encode(chunk.content)), 100)

    def test_semantic_chunking_empty(self):
        self.assertEqual(semantic_chunking([]), [])

    @patch("src.ingest.extract_text_from_pdf")
    def test_ingest_pdf_empty(self, mock_extract):
        mock_extract.return_value = []
        result = ingest_pdf("empty.pdf")
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
