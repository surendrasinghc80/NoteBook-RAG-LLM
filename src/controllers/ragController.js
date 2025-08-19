/**
 * RAG Controller
 *
 * Main controller handling all RAG (Retrieval-Augmented Generation) operations.
 * This controller manages multiple content types and provides endpoints for:
 *
 * Content Types Supported:
 * - PDF documents
 * - Web URLs
 * - YouTube video transcripts
 * - Raw text content
 *
 * Core Functionality:
 * - Content indexing and embedding generation
 * - Vector storage in Qdrant database
 * - Similarity search and retrieval
 * - RAG-based question answering
 */

import { indexPDF } from "../services/indexingService.js";
import { chatWithRAG } from "../services/chatService.js";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { YoutubeLoader } from "@langchain/community/document_loaders/web/youtube";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { QdrantVectorStore } from "@langchain/qdrant";
import { OpenAIEmbeddings, ChatOpenAI } from "@langchain/openai";
import { PromptTemplate } from "@langchain/core/prompts";

// In-memory storage for the last processed YouTube documents
// Used for reference and metadata retrieval
let lastYoutubeDocs = null;

// ========== YouTube Transcript Processing ==========

/**
 * Uploads and indexes a YouTube video transcript for RAG functionality
 *
 * Process:
 * 1. Validates YouTube URL from request
 * 2. Extracts transcript using YoutubeLoader
 * 3. Splits transcript into chunks for better retrieval
 * 4. Generates embeddings and stores in Qdrant
 * 5. Keeps reference in memory for metadata access
 *
 * @param {Object} req - Express request object with YouTube URL
 * @param {Object} res - Express response object
 */
export const uploadYoutubeTranscript = async (req, res) => {
  try {
    const { url } = req.body;

    // Validate required YouTube URL parameter
    if (!url) {
      return res.status(400).json({ error: "YouTube URL is required" });
    }

    // Initialize YouTube transcript loader with English language preference
    // addVideoInfo: true includes metadata like title, description, etc.
    const loader = YoutubeLoader.createFromUrl(url, {
      language: "en",
      addVideoInfo: true,
    });

    // Load transcript and video metadata
    const docs = await loader.load();
    lastYoutubeDocs = docs; // Store in memory for later reference

    // Split transcript into manageable chunks for better retrieval
    // Smaller chunks improve search accuracy and context relevance
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 200,
    });
    const splitDocs = await splitter.splitDocuments(docs);

    // Generate embeddings and store in unified collection
    await QdrantVectorStore.fromDocuments(splitDocs, new OpenAIEmbeddings({ model: "text-embedding-3-large" }), {
      url: process.env.QDRANT_URL,
      apiKey: process.env.QDRANT_API_KEY,
      collectionName: "notebook-llm-rag",
    });

    // Return success response with video metadata
    res.json({
      message: "YouTube transcript indexed successfully",
      videoTitle: docs[0]?.metadata?.title,
      totalChunks: splitDocs.length,
    });
  } catch (error) {
    console.error("YouTube upload error:", error);
    res.status(500).json({ error: error.message });
  }
};

/**
 * Answers questions about indexed YouTube video transcripts using RAG
 *
 * Process:
 * 1. Validates question from request
 * 2. Connects to YouTube documents collection in Qdrant
 * 3. Performs similarity search to find relevant transcript segments
 * 4. Uses retrieved context to generate accurate answers
 * 5. Returns answer with video metadata
 *
 * @param {Object} req - Express request object with user question
 * @param {Object} res - Express response object
 */
export const askYoutubeQuestion = async (req, res) => {
  try {
    const { question } = req.body;

    // Validate required question parameter
    if (!question) {
      return res.status(400).json({ error: "Question is required" });
    }

    // Connect to existing YouTube documents collection
    const vectorStore = new QdrantVectorStore(new OpenAIEmbeddings({ model: "text-embedding-3-large" }), {
      url: process.env.QDRANT_URL,
      apiKey: process.env.QDRANT_API_KEY,
      collectionName: "notebook-llm-rag",
    });

    // Search for the most relevant transcript segments (top 4 results)
    const results = await vectorStore.similaritySearch(question, 4);
    const context = results.map((r) => r.pageContent).join("\n");

    // Initialize ChatOpenAI model for response generation
    const model = new ChatOpenAI({ model: "gpt-4o-mini" });

    // Create prompt template for YouTube transcript Q&A
    const prompt = new PromptTemplate({
      template: `You are given a transcript from a YouTube video.
Context: {context}
Question: {question}
Answer in a clear and concise way.`,
      inputVariables: ["context", "question"],
    });

    // Format prompt with retrieved context and user question
    const chainPrompt = await prompt.format({ context, question });

    // Generate response using the formatted prompt
    const response = await model.invoke(chainPrompt);

    // Return answer with video metadata
    res.json({
      answer: response.content,
      author: lastYoutubeDocs?.[0]?.metadata?.author || "Unknown",
      title: lastYoutubeDocs?.[0]?.metadata?.title || "Unknown",
    });
  } catch (error) {
    console.error("YouTube QA error:", error);
    res.status(500).json({ error: error.message });
  }
};

// ========== Web URL Processing ==========

// In-memory storage for URL documents in this server session
let lastUrlDocs = [];

/**
 * Indexes web URL content for RAG functionality
 *
 * Process:
 * 1. Validates URL(s) from request body
 * 2. Loads web page content using CheerioWebBaseLoader
 * 3. Normalizes and augments document metadata
 * 4. Splits content into chunks for better retrieval
 * 5. Generates embeddings and stores in Qdrant
 * 6. Keeps reference in memory for session access
 *
 * @param {Object} req - Express request object with url or urls
 * @param {Object} res - Express response object
 */
export async function urlLoaderController(req, res) {
  try {
    const { url, urls } = req.body;

    // Handle both single URL and multiple URLs input
    const list = Array.isArray(urls) ? urls : url ? [url] : [];
    if (list.length === 0) {
      return res
        .status(400)
        .json({ error: "Provide 'url' (string) or 'urls' (array) in body." });
    }

    // Validate Browserbase configuration (though using Cheerio loader)
    // This check might be legacy from previous Browserbase implementation
    if (
      !process.env.BROWSERBASE_API_KEY ||
      !process.env.BROWSERBASE_PROJECT_ID
    ) {
      return res.status(500).json({
        error:
          "Missing BROWSERBASE_API_KEY or BROWSERBASE_PROJECT_ID in .env. Please configure Browserbase credentials.",
      });
    }

    // Load web pages using Cheerio for HTML parsing
    // textContent: true extracts only text content, ignoring HTML tags
    const loader = new CheerioWebBaseLoader(list, { textContent: true });
    const docs = await loader.load();

    // Normalize and augment document metadata for better organization
    const docsWithMeta = docs.map((d, i) => ({
      ...d,
      metadata: {
        ...(d.metadata || {}),
        source: "web",
        type: "web",
        url: d.metadata?.source || list[i] || d.metadata?.url,
        title: d.metadata?.title,
      },
    }));

    // Split documents into chunks optimized for web content
    // Larger chunk size (2000) for web pages which tend to have more context
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1500,
      chunkOverlap: 200,
    });
    const splitDocs = await splitter.splitDocuments(docsWithMeta);

    // Generate embeddings and store in main RAG collection
    await QdrantVectorStore.fromDocuments(
      splitDocs,
      new OpenAIEmbeddings({ model: "text-embedding-3-large" }),
      {
        url: process.env.QDRANT_URL || "http://localhost:6333",
        collectionName: "notebook-llm-rag",
      }
    );

    // Store processed documents in memory for session access
    lastUrlDocs = splitDocs;

    // Return success response with indexing statistics
    return res.json({
      message: "URL(s) indexed successfully",
      urlsIndexed: list.length,
      chunksIndexed: splitDocs.length,
    });
  } catch (error) {
    console.error("Error indexing URL(s):", error);
    return res.status(500).json({ error: error.message });
  }
}

/**
 * Retrieves indexed URL documents from memory
 *
 * Returns a summary of URL documents that have been indexed in the current
 * server session. Limits response size by showing only first 50 chunks
 * with content previews to avoid large payloads.
 *
 * @param {Object} req - Express request object
 * @param {Object} res - Express response object
 */
export async function getUrlLoaderController(req, res) {
  try {
    // Check if any URL documents have been indexed in this session
    if (!lastUrlDocs.length) {
      return res.status(404).json({
        message: "No URL documents indexed in this server session yet.",
      });
    }

    // Create lightweight summary to avoid sending large payloads
    // Only show first 200 characters of each chunk as preview
    const summary = lastUrlDocs.slice(0, 50).map((d, idx) => ({
      idx,
      preview: d.pageContent.slice(0, 200),
      metadata: d.metadata,
    }));

    return res.json({
      totalChunks: lastUrlDocs.length,
      preview: summary,
    });
  } catch (error) {
    console.error("Error fetching URL docs:", error);
    return res.status(500).json({ error: error.message });
  }
}

// ========== Raw Text Processing ==========

/**
 * Indexes raw text content for RAG functionality
 *
 * Process:
 * 1. Validates text content from request body
 * 2. Splits text into chunks using RecursiveCharacterTextSplitter
 * 3. Generates embeddings using OpenAI
 * 4. Stores chunks in dedicated notebook_docs collection
 *
 * @param {Object} req - Express request object with text content
 * @param {Object} res - Express response object
 */
export async function addRawTextController(req, res) {
  try {
    const { text } = req.body;

    // Validate required text parameter
    if (!text) {
      return res.status(400).json({ error: "Text is required" });
    }

    // Split text into optimal chunks for embedding and retrieval
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 200,
    });

    // Create documents from raw text input
    const docs = await splitter.createDocuments([text]);

    // Generate embeddings and store in dedicated notebook collection
    const vectorStore = await QdrantVectorStore.fromDocuments(
      docs,
      new OpenAIEmbeddings({ model: "text-embedding-3-large" }),
      {
        url: process.env.QDRANT_URL || "http://localhost:6333",
        collectionName: "notebook-llm-rag",
      }
    );

    // Return success response with chunk count
    res.json({ message: "Text indexed successfully", chunks: docs.length });
  } catch (err) {
    console.error("Error indexing text:", err);
    res.status(500).json({ error: "Failed to index text" });
  }
}

// ========== PDF Document Processing ==========

/**
 * Handles PDF file upload and indexing for RAG functionality
 *
 * Process:
 * 1. Validates uploaded PDF file from multer middleware
 * 2. Delegates PDF processing to indexingService
 * 3. Returns indexing results to client
 *
 * @param {Object} req - Express request object with uploaded file
 * @param {Object} res - Express response object
 */
export async function indexPDFUploadController(req, res) {
  try {
    // Validate that a PDF file was uploaded via multer middleware
    if (!req.file) {
      return res.status(400).json({ error: "No PDF file uploaded" });
    }

    // Process PDF using the dedicated indexing service
    const result = await indexPDF(req.file.path);

    // Return processing results
    res.json(result);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
}

// POST /api/rag/chat
export async function chatController(req, res) {
  try {
    const { query } = req.body;
    if (!query) {
      return res.status(400).json({ error: "User query is required" });
    }

    const response = await chatWithRAG(query);
    res.json({ answer: response });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
}

// POST /api/rag/notebook-docs
export async function getNotebookDocsController(req, res) {
  try {
    const { query, limit = 5 } = req.body;

    if (!query) {
      return res
        .status(400)
        .json({ error: "Query is required in request body" });
    }

    // Create vector store instance for notebook_docs collection
    const vectorStore = new QdrantVectorStore(
      new OpenAIEmbeddings({ model: "text-embedding-3-large" }),
      {
        url: process.env.QDRANT_URL || "http://localhost:6333",
        collectionName: "notebook-llm-rag",
      }
    );

    // Search for relevant documents
    const retriever = vectorStore.asRetriever({ k: parseInt(limit) });
    const relevantDocs = await retriever.invoke(query);

    // Format the response
    const results = relevantDocs.map((doc, index) => ({
      id: index + 1,
      content: doc.pageContent,
      metadata: doc.metadata,
      score: doc.score || null,
    }));

    res.json({
      query,
      results,
      total: results.length,
    });
  } catch (error) {
    console.error("Error retrieving notebook docs:", error);
    res.status(500).json({ error: error.message });
  }
}
