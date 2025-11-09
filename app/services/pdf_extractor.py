import fitz  # PyMuPDF
import re
import camelot
from sentence_transformers import SentenceTransformer
from docling.document_converter import DocumentConverter
from typing import Dict, List

from .models import EmbeddingModelsPipeline


class PDFExtractor:
    def __init__(self):
        self.model_suite = EmbeddingModelsPipeline()
        self.model = self.model_suite.embedding_model
        self.tokenizer = self.model.tokenizer
        self.max_tokens = 128

    
    def clean_content(self, content):
        # Remove unnecessary whitespace and newlines
        content = re.sub(r'\s+', ' ', content).strip()
        content = re.sub(r'[-\.]{5,}', '', content).strip()
        
        # Handle table-like structures
        if '|' in content:
            rows = content.split('|')
            content = "Table: " + " | ".join(row.strip() for row in rows if row.strip())
        
        # Remove or replace special characters (Removes other than provided below in the regex pattern)
        content = re.sub(r'[^\w\s\.\,\:\;\-\(\)\[\]\{\}@]', '', content)
        
        return content
    
    def chunk_long_sentence(self, sentence: str) -> List[str]:
        print(f"This sentence is bigger in tokens and hence breakign it further \n Sentence: \n{sentence}\n")
        words = sentence.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            word_length = len(self.tokenizer.encode(word))
            if current_length + word_length > self.max_tokens:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_length = 0
            current_chunk.append(word)
            current_length += word_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def chunk_text(self, text:str) -> List[str]:
        chunks = []
        current_chunk = []
        current_length = 0

        sentences = re.split("(?<=[.!?]) +", text)

        for sentence in sentences:
            sentence_tokens = self.tokenizer.encode(sentence)
            sentence_length = len(sentence_tokens)

            if current_length + sentence_length <= self.max_tokens:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_length = 0

                if sentence_length > self.max_tokens:
                    sentence_chunks = self.chunk_long_sentence(sentence)
                    chunks.extend(sentence_chunks)
                else:
                    current_chunk.append(sentence)
                    current_length = sentence_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def generate_chunks(self, structured_content):

        section_content = {}
        for section, content in structured_content.items():
            content = self.clean_content(content)
            content_tokens = self.tokenizer.encode(content)
            content_length = len(content_tokens)

            if content_length <= self.max_tokens:
                section_content[section] = content
                # print(f"Section '{section}' content tokens length: {content_length}")
            else:
                # print(f"Chunking section '{section}' (original length: {content_length})")
                chunks = self.chunk_text(content)
                for i, chunk in enumerate(chunks, 1):
                    chunk_key = f"{section}_{i}"
                    section_content[chunk_key] = chunk
                    # chunk_length = len(self.tokenizer.encode(chunk))
                    # print(f"  Chunk {i} length: {chunk_length}")

        return section_content
    
    def create_structured_content(self, text_list):
        
        structured_content = {}
        current_section = None

        for line in text_list:
            line = line.strip()

            # Identify section headers (e.g., ## Section Title)
            if line.startswith('## '):
                current_section = line[3:]  # Get section title without '## '
                structured_content[current_section] = []
            elif current_section:
                # Add content to the current section
                structured_content[current_section].append(line)
        
        for section, content in structured_content.items():
            structured_content[section] = "\n".join(content)

        return structured_content 
    
    def parse_text(self, pdf_path: str):

        tables_list = []
        
        converter = DocumentConverter()
        result = converter.convert(pdf_path)
        
        extracted_text = result.document.export_to_markdown()
        extracted_tables = result.document.tables
        
        # Iterate over each table in the document
        for i, table in enumerate(extracted_tables):
            # Export the table to a DataFrame
            df = table.export_to_dataframe()
            
            # Optionally, add the table index to the DataFrame for identification
            df['Table Index'] = i  # Add a column to identify the table    
            # Store the DataFrame in the list
            tables_list.append(df)
        
        # Step 1: Split the text into lines
        lines = extracted_text.split('\n')
        cleaned_lines = [line for line in lines if line.strip()]

        return cleaned_lines, tables_list

   
class Dummy:

    def clean_text(self, text):
        # Remove extra new lines and normalize spaces
        text = re.sub(r"Page \d+ of \d+", "", text)
        text = re.sub(
            r"[^a-zA-Z0-9\s.,:@()/-]", "", text
        )  # Keep alphanumeric and basic punctuations.
        text = re.sub(
            r"\n+", " ", text
        )  # Replace multiple new lines with a single space
        text = re.sub(r"\s+", " ", text)  # Replace multiple spaces with a single space
        return text.strip()

    def process_tables(self, tables):
        if len(tables) > 0:
            for i in range(len(tables)):
                table_text = ", ".join([":".join(row) for row in tables[i].df.values])
            return table_text
        else:
            return " "

    def extract_tables_from_pdf(self, pdf_path):
        """Extract tables from the PDF using Camelot."""
        # Extract tables using Camelot
        tables = camelot.read_pdf(
            pdf_path, pages="all", flavor="lattice"
        )  # Use 'stream' if needed
        return self.process_tables(tables)

    def read_document(self, pdf_path):
        tables_text = self.extract_tables_from_pdf(pdf_path)
        # print(f"Text from tables after processing :: {tables_text}\n")

        text = self.extract_text_from_pdf(pdf_path)
        full_text = tables_text + "\n" + text
        # print(f"Text after concatenating raw text and processed text from tables :: {full_text}")

        cleaned_text = self.clean_text(full_text)
        # print(f"Cleaned text {cleaned_text}")

        return cleaned_text
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from the PDF using PyMuPDF."""
        with fitz.open(pdf_path) as doc:
            text = ""
            for page in doc:
                text += page.get_text()

        return text