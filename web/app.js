import * as detector from "./detector/detect.js";
import * as browserGemini from "./gemini.js";
import { guardPreview } from "./lib.js";
import { createSketchpad } from "./sketchpad.js";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const KEY = "napkin.gemini-key";

const state = {
  source: "draw",
  photo: null, // Blob of the chosen photo
  versions: [], // { label, html }
  current: -1,
  width: matchMedia("(max-width: 880px)").matches ? 390 : 1200,
  view: "preview",
  busy: false,
  server: false, // true when served by napkin/server.py
  engine: "detector", // "detector" (free, in the browser) or "gemini"
  prompts: null,
};

const pad = createSketchpad($("pad"), update);

function update() {
  const hasSketch = state.source === "draw" ? !pad.isEmpty() : Boolean(state.photo);
  const html = state.versions[state.current]?.html;
  $("generate").disabled = state.busy || !hasSketch;
  $("generate").textContent = state.busy ? "Working…" : "Build page";
  $("copy").disabled = $("download").disabled = !html;
  $("instruction").disabled = state.busy || !html;
  $("refine").querySelector("button").disabled = state.busy || !html;
  $("placeholder").hidden = Boolean(html) || state.busy;
  $("inking").hidden = !state.busy;
  $("frame").hidden = !html || state.view !== "preview";
  $("code").hidden = !html || state.view !== "code";
}

function fit() {
  // Render at the chosen device width, then scale down to whatever space the pane has.
  const box = $("output");
  const scale = Math.min(1, box.clientWidth / state.width);
  const frame = $("preview");
  frame.style.width = `${state.width}px`;
  frame.style.height = `${box.clientHeight / scale}px`;
  frame.style.transform = `scale(${scale})`;
  frame.style.left = `${Math.max(0, (box.clientWidth - state.width * scale) / 2)}px`;
}

function show(index) {
  state.current = index;
  const { html } = state.versions[index];
  $("preview").srcdoc = guardPreview(html);
  $("frame").classList.remove("reveal");
  void $("frame").offsetWidth; // restart the wipe
  $("frame").classList.add("reveal");
  $("code").textContent = html;
  $("versions").replaceChildren(
    ...state.versions.map((version, i) => {
      const item = document.createElement("li");
      const button = Object.assign(document.createElement("button"), { type: "button", textContent: version.label, title: version.label });
      button.setAttribute("aria-pressed", String(i === index));
      button.addEventListener("click", () => show(i));
      item.append(button);
      return item;
    }),
  );
  update();
  fit();
}

function say(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

async function sketchBlob() {
  const source = state.source === "draw" ? $("pad") : await createImageBitmap(state.photo, { imageOrientation: "from-image" });
  const scale = Math.min(1, 1600 / Math.max(source.width, source.height));
  const canvas = new OffscreenCanvas(Math.round(source.width * scale), Math.round(source.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 }); // also strips photo metadata
}

async function post(path, options) {
  options.headers = { ...options.headers, "X-Napkin": "studio" };
  const response = await fetch(path, { method: "POST", ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  state.checkNote = "checked" in body ? (!body.checked ? " The self-check failed, so this is the first draft." : body.changed ? " The self-check made fixes." : " The self-check found nothing to fix.") : "";
  return body.html;
}

function visitorKey() {
  const key = sessionStorage.getItem(KEY);
  if (!key) $("key-dialog").showModal();
  return key;
}

// `local` runs entirely in this tab, so it needs neither a server nor a key.
async function run(label, viaServer, viaBrowser, local = false) {
  const key = state.server || local ? null : visitorKey();
  if (!state.server && !local && !key) return false;
  state.busy = true;
  update();
  state.checkNote = "";
  const started = Date.now();
  const tick = () => say(`${label}… ${Math.round((Date.now() - started) / 1000)} s`);
  tick();
  const timer = setInterval(tick, 1000);
  try {
    const html = await (state.server && !local ? viaServer() : viaBrowser(key));
    state.versions.push({ label: `v${state.versions.length + 1}`, html });
    show(state.versions.length - 1);
    const seconds = Math.round((Date.now() - started) / 1000);
    say(`Done in ${seconds || "under 1"} s.${state.checkNote}`);
    return true;
  } catch (error) {
    say(error.message || "Something went wrong.", true);
    return false;
  } finally {
    clearInterval(timer);
    state.busy = false;
    update();
  }
}

async function generate() {
  const jpeg = await sketchBlob();
  if (state.engine === "detector") {
    await run("Finding the elements", null, () => detector.generate(jpeg), true);
    return;
  }
  const form = new FormData();
  form.append("file", jpeg, "sketch.jpg");
  await run(
    "Reading your sketch",
    () => post($("check").checked ? "api/generate?check=true" : "api/generate", { body: form }),
    (key) => browserGemini.generate(key, state.prompts, jpeg),
  );
}

async function refine(event) {
  event.preventDefault();
  const instruction = $("instruction").value.trim();
  if (!instruction) return;
  const { html } = state.versions[state.current];
  const done = await run(
    "Applying your change",
    () => post("api/refine", { headers: { "Content-Type": "application/json" }, body: JSON.stringify({ html, instruction }) }),
    (key) => browserGemini.refine(key, state.prompts, html, instruction),
  );
  if (done) $("instruction").value = "";
}

function pick(selector, chosen) {
  for (const button of all(selector)) button.setAttribute("aria-pressed", String(button === chosen));
}

function setEngine(engine) {
  state.engine = engine;
  pick("[data-engine]", document.querySelector(`[data-engine="${engine}"]`));
  for (const note of all("[data-engine-note]")) note.hidden = note.dataset.engineNote !== engine;
  $("check-option").hidden = !(state.canCheck && engine === "gemini");
}

function setSource(source) {
  state.source = source;
  pick("[data-source]", document.querySelector(`[data-source="${source}"]`));
  $("pad").toggleAttribute("hidden", source !== "draw");
  $("draw-tools").hidden = source !== "draw";
  $("photo").hidden = source !== "photo";
  update();
}

function setPhoto(blob) {
  if (!blob?.type.startsWith("image/")) return say("That isn't an image file.", true);
  state.photo = blob;
  URL.revokeObjectURL($("photo-image").src);
  $("photo-image").src = URL.createObjectURL(blob);
  $("photo-image").hidden = false;
  setSource("photo");
  say("");
}

async function loadExample(example) {
  say("Loading example…");
  try {
    const [sketch, html] = await Promise.all([
      fetch(`examples/${example.sketch}`).then((r) => r.blob()),
      fetch(`examples/${example.html}`).then((r) => r.text()),
    ]);
    setPhoto(sketch);
    state.versions = [{ label: "v1", html }];
    show(0);
    say(`${example.title}: saved output from ${example.model}.`);
  } catch {
    say("Couldn't load that example.", true);
  }
}

function listen() {
  for (const b of all("[data-source]")) b.addEventListener("click", () => setSource(b.dataset.source));
  for (const b of all("[data-tool]")) b.addEventListener("click", () => (pick("[data-tool]", b), pad.setTool(b.dataset.tool)));
  for (const b of all("[data-view]")) b.addEventListener("click", () => { pick("[data-view]", b); state.view = b.dataset.view; update(); fit(); });
  for (const b of all("[data-width]")) b.addEventListener("click", () => { pick("[data-width]", b); state.width = Number(b.dataset.width); fit(); });
  for (const b of all("[data-engine]")) b.addEventListener("click", () => setEngine(b.dataset.engine));
  $("undo").addEventListener("click", pad.undo);
  $("clear").addEventListener("click", pad.clear);
  $("generate").addEventListener("click", generate);
  $("refine").addEventListener("submit", refine);
  $("file").addEventListener("change", (e) => e.target.files[0] && setPhoto(e.target.files[0]));
  for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
    $("drop").addEventListener(type, (e) => {
      e.preventDefault();
      $("drop").classList.toggle("dragging", type === "dragenter" || type === "dragover");
      if (type === "drop") setPhoto(e.dataTransfer.files[0]);
    });
  }
  window.addEventListener("paste", (e) => e.clipboardData.files[0] && setPhoto(e.clipboardData.files[0]));
  window.addEventListener("resize", fit);
  $("copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.versions[state.current].html);
      say("Copied.");
    } catch {
      say("The browser blocked copying. Use the Code tab.", true);
    }
  });
  $("download").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([state.versions[state.current].html], { type: "text/html" }));
    Object.assign(document.createElement("a"), { href: url, download: "page.html" }).click();
    URL.revokeObjectURL(url);
  });
  $("key-button").addEventListener("click", () => $("key-dialog").showModal());
  $("key-dialog").addEventListener("close", () => {
    const key = $("key").value.trim();
    if ($("key-dialog").returnValue === "save" && key) {
      sessionStorage.setItem(KEY, key);
      setEngine("gemini");
      say("Key saved for this tab. Press Build page.");
    }
    $("key").value = "";
  });
}

async function start() {
  listen();
  pick("[data-width]", document.querySelector(`[data-width="${state.width}"]`));
  update();
  state.prompts = await (await fetch("prompts.json")).json();
  try {
    const health = await (await fetch("api/health")).json();
    state.server = health.ok === true;
    state.canCheck = health.selfCheck === true;
  } catch {
    state.server = false;
  }
  $("key-button").hidden = state.server;
  if (state.server || sessionStorage.getItem(KEY)) setEngine("gemini");
  try {
    const examples = await (await fetch("examples/index.json")).json();
    $("examples").replaceChildren(
      ...examples.map((example) => {
        const item = document.createElement("li");
        const button = Object.assign(document.createElement("button"), { type: "button" });
        const thumb = Object.assign(new Image(), { src: `examples/${example.sketch}`, alt: "" });
        button.append(thumb, Object.assign(document.createElement("span"), { textContent: example.title }));
        button.setAttribute("aria-pressed", "false");
        button.addEventListener("click", () => {
          for (const other of $("examples").querySelectorAll("button")) {
            other.setAttribute("aria-pressed", String(other === button));
          }
          loadExample(example);
        });
        item.append(button);
        return item;
      }),
    );
    if (examples.length) $("examples").querySelector("button").click();
  } catch {
    document.querySelector(".examples").hidden = true;
  }
}

start();
