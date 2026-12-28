// Used only by the hosted static demo: calls Gemini straight from the browser with the
// visitor's own key. Nothing passes through a server of ours.
import { extractHtml } from "./lib.js";

export const MODEL = "gemini-3.5-flash-lite";
const ENDPOINT = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`;

async function ask(key, parts) {
  const response = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify({ contents: [{ parts }] }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 429) throw new Error("Gemini's rate limit was reached. Wait a minute and retry.");
    throw new Error(body.error?.message || `Gemini returned an error (${response.status}).`);
  }
  const reply = body.candidates?.[0]?.content?.parts ?? [];
  return extractHtml(reply.filter((p) => !p.thought).map((p) => p.text || "").join(""));
}

export async function generate(key, prompts, jpeg) {
  const data = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.readAsDataURL(jpeg);
  });
  return ask(key, [{ inline_data: { mime_type: "image/jpeg", data } }, { text: prompts.generate }]);
}

export function refine(key, prompts, html, instruction) {
  return ask(key, [{ text: `${prompts.refine}\n\nRequested change: ${instruction}\n\n${html}` }]);
}
