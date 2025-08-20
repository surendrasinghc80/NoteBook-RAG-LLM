/**
 * Notebook LLM RAG Server
 *
 * A Node.js/Express server that provides RAG (Retrieval-Augmented Generation) capabilities
 * for multiple content types including PDFs, web URLs, YouTube videos, and raw text.
 *
 * Features:
 * - PDF document indexing and search
 * - Web URL content extraction and indexing
 * - YouTube transcript processing
 * - RAG-based chat functionality
 * - Vector storage using Qdrant
 * - OpenAI embeddings and chat completions
 */

import express from "express";
import dotenv from "dotenv";
import ragRoutes from "./src/routes/ragRoutes.js";
import cors from "cors";

// Load environment variables from .env file
dotenv.config();

// Initialize Express application
const app = express();

// Middleware to parse JSON request bodies with increased size limits
app.use(express.json({ limit: '100mb' }));
app.use(express.urlencoded({ limit: '100mb', extended: true }));

// Enable CORS for all routes
app.use(cors());

// Mount RAG routes under /api/rag prefix
// All RAG-related endpoints will be accessible at /api/rag/*
app.use("/api/rag", ragRoutes);

// Start server on specified port or default to 5000
const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`✅ Server running on http://localhost:${PORT}`);
});
