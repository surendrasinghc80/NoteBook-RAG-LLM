/**
 * Qdrant Vector Database Configuration
 * 
 * Provides configuration and utilities for connecting to Qdrant vector database.
 * Qdrant is used to store and retrieve document embeddings for similarity search
 * in the RAG (Retrieval-Augmented Generation) pipeline.
 * 
 * Features:
 * - Vector storage for document chunks
 * - Similarity search capabilities
 * - Multiple collection support
 * - OpenAI embeddings integration
 */

import { QdrantVectorStore } from "@langchain/qdrant";
import { OpenAIEmbeddings } from "@langchain/openai";
import dotenv from "dotenv";
import path from "path";

// Load environment variables from parent directory
dotenv.config({ path: path.resolve("../.env") });

/**
 * Creates and returns a configured Qdrant vector store instance
 * 
 * @param {string} collectionName - Name of the Qdrant collection to use
 * @returns {QdrantVectorStore} Configured vector store instance
 */
export async function getVectorStore(collectionName = "notebook-llm-rag") {
  // Initialize OpenAI embeddings with the large model for better accuracy
  const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-large",
  });

  // Return configured Qdrant vector store
  return new QdrantVectorStore(embeddings, {
    url: process.env.QDRANT_URL || "http://localhost:6333",
    collectionName,
  });
}
