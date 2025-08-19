import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { QdrantVectorStore } from "@langchain/qdrant";
import dotenv from "dotenv";
import path from "path";

// Load environment variables from parent directory
dotenv.config({ path: path.resolve("../.env") });

async function init() {
  const pdfFilePath = "./science-class-8.pdf";

  // Use PDFLoader with page splitting enabled for better text extraction
  const loader = new PDFLoader(pdfFilePath, {
    splitPages: true, // Split into individual pages
    parsedItemSeparator: " ", // Use space as separator instead of newline
  });

  const docs = await loader.load();

  console.log(`Original documents: ${docs.length}`);

  // Let's examine what we actually have
  docs.forEach((doc, index) => {
    const content = doc.pageContent?.trim() || "";
    console.log(
      `Page ${index + 1}: ${
        content.length
      } chars, content: "${content.substring(0, 100)}..."`
    );
  });

  // Filter out completely empty documents but be more lenient
  const filteredDocs = docs.filter(
    (doc) => doc.pageContent && doc.pageContent.trim().length > 5 // Very lenient - just need some content
  );

  console.log(`Filtered documents: ${filteredDocs.length}`);

  if (filteredDocs.length > 0) {
    // Combine all pages into a single document for better processing
    const combinedContent = filteredDocs
      .map((doc) => doc.pageContent.trim())
      .filter((content) => content.length > 0)
      .join("\n\n");

    console.log(`Combined content length: ${combinedContent.length}`);
    console.log(
      `Combined content preview: "${combinedContent.substring(0, 300)}..."`
    );

    if (combinedContent.length > 100) {
      const combinedDoc = [
        {
          pageContent: combinedContent,
          metadata: { source: pdfFilePath, pages: filteredDocs.length },
        },
      ];
      await processDocuments(combinedDoc);
    } else {
      console.log(
        "Combined content is too short. This PDF likely contains mostly images or non-text content."
      );
    }
  } else {
    console.log(
      "No documents with any content found. The PDF might be image-based or corrupted."
    );
  }
}

async function processDocuments(docs) {
  // Debug: Check document content
  console.log(`Original documents: ${docs.length}`);
  console.log(
    "First document content length:",
    docs[0]?.pageContent?.length || 0
  );
  console.log(
    "First document preview:",
    docs[0]?.pageContent?.substring(0, 200) || "No content"
  );

  // Initialize text splitter
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  // Split documents into chunks
  const splitDocs = await textSplitter.splitDocuments(docs);

  console.log(`Split documents: ${splitDocs.length}`);

  if (splitDocs.length === 0) {
    console.log(
      "Warning: No documents were split. This might indicate empty documents or splitting issues."
    );
    return;
  }

  const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-large",
  });

  // Process documents in batches to avoid payload size limits
  const batchSize = 50; // Reduced batch size to stay well under 33MB limit
  let vectorStore = null;

  for (let i = 0; i < splitDocs.length; i += batchSize) {
    const batch = splitDocs.slice(i, i + batchSize);
    console.log(`Processing batch ${Math.floor(i / batchSize) + 1}/${Math.ceil(splitDocs.length / batchSize)} (${batch.length} documents)`);

    try {
      if (vectorStore === null) {
        // Create the vector store with the first batch
        vectorStore = await QdrantVectorStore.fromDocuments(
          batch,
          embeddings,
          {
            url: "http://localhost:6333",
            collectionName: "notebook-llm-rag",
          }
        );
      } else {
        // Add subsequent batches to the existing vector store
        await vectorStore.addDocuments(batch);
      }
      
      console.log(`Batch ${Math.floor(i / batchSize) + 1} processed successfully`);
    } catch (error) {
      console.error(`Error processing batch ${Math.floor(i / batchSize) + 1}:`, error.message);
      throw error;
    }
  }

  console.log("Indexing of documents is done....");
}

init();
