/**
 * OpenAI Configuration
 * 
 * Initializes and configures the OpenAI client for use throughout the application.
 * This client is used for:
 * - Generating embeddings for document chunks
 * - Chat completions for RAG responses
 * - Text processing and analysis
 */

import OpenAI from "openai";
import dotenv from "dotenv";

// Load environment variables
dotenv.config();

// Initialize OpenAI client with API key from environment variables
const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

// Export the configured client for use in other modules
export default client;
