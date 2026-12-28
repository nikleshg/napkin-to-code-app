// Finds where each label ended up, and counts form controls and images.
(wanted) => {
  const norm = (s) => (s || "").replace(/\s+/g, " ").trim().toLowerCase().replace(/[:*]+$/, "").trim();
  const box = (el) => el.getBoundingClientRect();
  const visible = (el) => {
    const r = box(el), s = getComputedStyle(el);
    return r.width > 1 && r.height > 1 && s.visibility !== "hidden" && s.display !== "none" && Number(s.opacity) > 0.05;
  };
  const elements = [...document.body.querySelectorAll("*")].filter(visible);
  const clickable = 'button, a, input[type=submit], input[type=button], [role=button]';
  const textOf = (el) => norm([el.innerText, el.getAttribute("placeholder"), el.getAttribute("aria-label"),
    ["submit", "button"].includes(el.type) ? el.value : ""].filter(Boolean)[0]);
  const found = wanted.map(([kind, label]) => {
    const target = norm(label);
    const hits = elements.map((el) => ({ el, text: textOf(el) })).filter((h) => h.text.includes(target));
    if (!hits.length) return null;
    const rank = (h) => [
      kind === "button" && !h.el.closest(clickable) ? 1 : 0,
      h.text === target ? 0 : 1,
      h.text.length,
      box(h.el).width * box(h.el).height,
    ];
    hits.sort((a, b) => { const x = rank(a), y = rank(b); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i] - y[i]; return 0; });
    const el = hits[0].el, r = box(el);
    return { x: r.x + r.width / 2, y: r.y + r.height / 2, clickable: Boolean(el.closest(clickable)) };
  });
  const fields = elements.filter((el) => el.matches("textarea, select, input:not([type=submit]):not([type=button]):not([type=hidden])"));
  const images = elements.filter((el) => el.matches("img, svg, [role=img]") && box(el).width >= 48 && box(el).height >= 48);
  // Everything on the page by kind and position, for the check that needs no reading.
  const at = (kind) => (el) => { const r = box(el); return { kind, x: r.x + r.width / 2, y: r.y + r.height / 2 + window.scrollY }; };
  const isCheck = (el) => el.matches("input[type=checkbox], input[type=radio]");
  const buttons = [...document.body.querySelectorAll('button, a, input[type=submit], input[type=button], [role=button]')]
    .filter((el) => visible(el) && !el.querySelector("img, h1, h2, h3, p, button") && !el.parentElement.closest("button, a"));
  const pictures = images.filter((el) => !el.closest("button, a, [role=button]") && !el.parentElement.closest("svg, [role=img]"));
  const writing = elements.filter((el) => !el.closest("button, a, [role=button], select, textarea, svg, label:has(input[type=checkbox]), label:has(input[type=radio])")
    && [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()))
    .filter((el) => !el.matches("label") || !el.control);
  const all = [
    ...buttons.map(at("button")),
    ...fields.filter((el) => !isCheck(el)).map(at("input")),
    ...fields.filter(isCheck).map(at("check")),
    ...pictures.map(at("image")),
    ...writing.map(at("text")),
  ];
  return { found, fields: fields.filter((el) => !isCheck(el)).length, checks: fields.filter(isCheck).length, images: images.length, all };
}
