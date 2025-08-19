/**
 * PDF Indexing Service
 * 
 * Handles the processing and indexing of PDF documents for RAG functionality.
 * This service extracts text from PDFs, splits it into manageable chunks,
 * generates embeddings, and stores them in Qdrant vector database.
 * 
 * Process Flow:
 * 1. Load PDF and extract text content
 * 2. Filter out empty or very short content
 * 3. Split documents into chunks for better retrieval
 * 4. Generate embeddings using OpenAI
 * 5. Store embeddings in Qdrant vector database
 */

import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { QdrantVectorStore } from "@langchain/qdrant";

/**
 * Indexes a PDF file by extracting text, splitting into chunks, and storing embeddings
 * 
 * @param {string} pdfFilePath - Path to the PDF file to be indexed
 * @param {string} collectionName - Name of the Qdrant collection to store embeddings
 * @returns {Object} Success message and metadata about the indexing process
 * @throws {Error} If no valid content is found in the PDF
 */
export async function indexPDF(
  pdfFilePath,
  collectionName = "notebook-llm-rag"
) {
  // Load PDF with page splitting enabled for better granularity
  const loader = new PDFLoader(pdfFilePath, { splitPages: true });
  const docs = await loader.load();

  // Filter out documents with minimal content (less than 5 characters)
  // This helps remove empty pages or pages with only whitespace
  const filteredDocs = docs.filter((doc) => doc.pageContent?.trim().length > 5);

  // Validate that we have content to work with
  if (filteredDocs.length === 0) {
    throw new Error("No valid content found in PDF.");
  }

  // Initialize text splitter with optimal chunk size for embeddings
  // 1000 characters with 200 character overlap ensures context preservation
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  // Split documents into smaller chunks for better retrieval accuracy
  const splitDocs = await textSplitter.splitDocuments(filteredDocs);

  // Initialize OpenAI embeddings with the large model for better semantic understanding
  const embeddings = new OpenAIEmbeddings({ model: "text-embedding-3-large" });

  // Create vector store and index all document chunks
  // This generates embeddings and stores them in Qdrant
  await QdrantVectorStore.fromDocuments(splitDocs, embeddings, {
    url: process.env.QDRANT_URL || "http://localhost:6333",
    collectionName,
  });

  // Return success response with metadata
  return { message: "✅ PDF indexed successfully", pages: filteredDocs.length };
}
