/**
 * RAG Chat Service
 *
 * Implements Retrieval-Augmented Generation (RAG) for answering user queries
 * using indexed document content. This service retrieves relevant document chunks
 * and uses them as context for generating accurate, grounded responses.
 *
 * Process Flow:
 * 1. Retrieve relevant document chunks based on user query
 * 2. Construct system prompt with retrieved context
 * 3. Generate response using OpenAI chat completion
 * 4. Return contextually grounded answer
 */

import client from "../config/openai.js";
import { getVectorStore } from "../config/qdrant.js";

/**
 * Performs RAG-based chat completion using indexed documents as context
 *
 * @param {string} userQuery - The user's question or query
 * @param {string} collectionName - Name of the Qdrant collection to search
 * @returns {string} AI-generated response based on retrieved context
 */
export async function chatWithRAG(
  userQuery,
  collectionName = "notebook-llm-rag"
) {
  // Get configured vector store for the specified collection
  const vectorStore = await getVectorStore(collectionName);

  // Create retriever that will fetch the top 3 most relevant chunks
  const retriever = vectorStore.asRetriever({ k: 3 });

  // Retrieve document chunks most similar to the user's query
  const relevantChunks = await retriever.invoke(userQuery);

  // Construct system prompt with retrieved context and instructions
  const SYSTEM_PROMPT = `
  You are an AI Assistant who resolves user queries using context from PDF documents.

  - Only answer from the given context.
  - Always cite the page number and PDF file name.
  - Do not invent information.

  Context:
  ${JSON.stringify(relevantChunks, null, 2)}
  `;

  // Generate response using OpenAI chat completion with context
  const response = await client.chat.completions.create({
    model: "gpt-4.1", // Using GPT-4 for better reasoning capabilities
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: userQuery },
    ],
  });

  // Return the generated response content
  return response.choices[0].message.content;
}
