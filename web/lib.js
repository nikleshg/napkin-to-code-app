// Pure helpers shared by the studio and the tests.

/** Pull the HTML document out of a model reply. Mirrors napkin/generator.py. */
export function extractHtml(reply) {
  let text = (reply || "").trim();
  const fenced = text.match(/```(?:html)?\s*\n([\s\S]*?)```/i);
  if (fenced) text = fenced[1].trim();
  const start = text.search(/<!doctype html|<html|<body|<div|<main|<section|<form/i);
  if (start < 0) throw new Error("The model didn't return a web page. Try a clearer sketch.");
  return text.slice(start).trim();
}

const POLICY = [
  "default-src 'none'",
  "script-src https://cdn.tailwindcss.com 'unsafe-inline' 'unsafe-eval'",
  "style-src 'unsafe-inline' https://fonts.googleapis.com",
  "font-src https://fonts.gstatic.com data:",
  "img-src https://placehold.co data:",
].join("; ");

/**
 * Model output is untrusted. The preview iframe is sandboxed without same-origin access, and
 * this policy also stops the page from sending data anywhere.
 */
export function guardPreview(html) {
  const meta = `<meta http-equiv="Content-Security-Policy" content="${POLICY}">`;
  const doctype = html.match(/^\s*<!doctype[^>]*>/i);
  const at = doctype ? doctype[0].length : 0;
  return html.slice(0, at) + meta + html.slice(at);
}
