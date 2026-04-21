import { GoogleGenAI } from "@google/genai";

const apiKey = process.env.GEMINI_API_KEY;

if (!apiKey) {
  console.warn("GEMINI_API_KEY is not set in process.env");
}

export const ai = new GoogleGenAI({ apiKey: apiKey || "" });

const MODEL_NAME = "gemini-3-flash-preview";
const EMBEDDING_MODEL = "gemini-embedding-2-preview";

export async function generateEmbeddings(text: string): Promise<number[]> {
  const result = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: [text],
  });
  
  if (!result.embeddings || result.embeddings.length === 0) {
    throw new Error("Failed to generate embedding: No results returned from API");
  }
  
  return result.embeddings[0].values;
}

export async function generateBatchEmbeddings(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];
  
  const result = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: texts,
  });
  
  if (!result.embeddings) {
    throw new Error("Failed to generate batch embeddings: No results returned from API");
  }
  
  return result.embeddings.map(e => e.values);
}

export async function getStreamingChat(systemInstruction: string) {
  return ai.chats.create({
    model: MODEL_NAME,
    config: {
      systemInstruction,
      temperature: 0.7,
    },
  });
}

export async function generateGroundedResponse(prompt: string, context: string) {
  const systemInstruction = `
    You are a helpful, accurate AI assistant. 
    Use the provided DOCUMENT CONTEXT to answer the user's question.
    
    RULES:
    1. Only answer based on the provided context.
    2. If the answer is not in the context, say: "I don't know based on the provided documents."
    3. Be concise and professional.
    4. Cite your sources if available.
    
    DOCUMENT CONTEXT:
    ${context}
  `;

  return ai.models.generateContent({
    model: MODEL_NAME,
    contents: prompt,
    config: {
      systemInstruction,
    }
  });
}
