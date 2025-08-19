import { OpenAIEmbeddings } from "@langchain/openai";
import { QdrantVectorStore } from "@langchain/qdrant";
import OpenAi from "openai";
import dotenv from "dotenv";
import path from "path";

dotenv.config({ path: path.resolve("../.env") });

const client = new OpenAi({
  apiKey: process.env.OPENAI_API_KEY,
});

async function chat() {
  const userQuery = "Case Study— The Taj Mahal";

  const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-large",
  });

  const vectorStore = await QdrantVectorStore.fromExistingCollection(
    embeddings,
    {
      url: process.env.QDRANT_URL,
      collectionName: "notebook-llm-rag",
    }
  );

  const retriever = vectorStore.asRetriever({
    k: 3,
  });

  const releventChunks = await retriever.invoke(userQuery);

  const SYSTEM_PROMPT = `
  You are an AI Assistant who helps resloving user query based on the context available to yo from an PDF file with the content and the page number.

  Only answer based on the available context from the file only. Do not make up any information.
  Also include the page number from the PDF file in the answer and aslo inclue PDF file name also.

  Context:
  ${JSON.stringify(releventChunks)}
  `;

  const response = await client.chat.completions.create({
    model: "gpt-4.1",
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: userQuery },
    ],
  });

  console.log(`--> ${response.choices[0].message.content}`);
}

chat();
