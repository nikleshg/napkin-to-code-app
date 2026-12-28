// Turns detected boxes into a page with plain code: nest what sits inside a card, then cut the
// rest into rows and columns wherever there is a gap. No model is involved after detection.

const width = (b) => b.x2 - b.x1;
const height = (b) => b.y2 - b.y1;
const bounds = (items) => ({
  x1: Math.min(...items.map((b) => b.x1)), y1: Math.min(...items.map((b) => b.y1)),
  x2: Math.max(...items.map((b) => b.x2)), y2: Math.max(...items.map((b) => b.y2)),
});

export function nest(boxes) {
  const nodes = boxes.map((b) => ({ ...b, children: [] }));
  const cards = nodes.filter((n) => n.name === "box").sort((a, b) => width(a) * height(a) - width(b) * height(b));
  const top = [];
  for (const node of nodes) {
    const inside = (card) => {
      if (card === node || width(card) * height(card) <= width(node) * height(node)) return false;
      const w = Math.min(card.x2, node.x2) - Math.max(card.x1, node.x1);
      const h = Math.min(card.y2, node.y2) - Math.max(card.y1, node.y1);
      return w > 0 && h > 0 && (w * h) / (width(node) * height(node)) > 0.7;
    };
    const parent = cards.find(inside);
    (parent ? parent.children : top).push(node);
  }
  return top;
}

// Groups whose extents along one axis overlap. A little overlap is forgiven: sketches are shaky.
function bands(items, start, end) {
  const groups = [];
  let reach = -Infinity;
  for (const item of [...items].sort((a, b) => a[start] - b[start])) {
    const slack = (item[end] - item[start]) * 0.2;
    if (item[start] + slack >= reach) groups.push([item]);
    else groups.at(-1).push(item);
    reach = Math.max(reach, item[end] - slack);
  }
  return groups;
}

// A tree of {items} stacked ("column") or side by side ("row").
export function arrange(items) {
  if (items.length === 1) return items[0];
  const rows = bands(items, "y1", "y2");
  if (rows.length > 1) return { direction: "column", items: rows.map(arrange), ...bounds(items) };
  const columns = bands(items, "x1", "x2");
  if (columns.length > 1) return { direction: "row", items: columns.map(arrange), ...bounds(items) };
  return { direction: "column", items: [...items].sort((a, b) => a.y1 - b.y1), ...bounds(items) };
}

const percent = (part, whole) => `${Math.max(0, Math.min(100, (100 * part) / whole)).toFixed(1)}%`;
const PICTURE =
  "data:image/svg+xml," +
  encodeURIComponent("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100' preserveAspectRatio='none'><rect width='100' height='100' fill='#e3e7ee'/><path d='M0 100L34 48l20 28 16-20 30 44z' fill='#aab3c2'/><circle cx='72' cy='28' r='9' fill='#aab3c2'/></svg>");

function leaf(node, unit) {
  const shape = `aspect-ratio:${Math.round(width(node))}/${Math.max(1, Math.round(height(node)))}`;
  if (node.name === "button") return `<button type="button" style="${shape}">Button</button>`;
  if (node.name === "input") {
    return height(node) > unit * 4
      ? `<textarea aria-label="Field" placeholder="Type here" style="${shape}"></textarea>`
      : `<input aria-label="Field" placeholder="Type here" style="${shape}">`;
  }
  if (node.name === "image") return `<img alt="Image placeholder" src="${PICTURE}" style="${shape}">`;
  if (node.name === "text") {
    const lines = Math.round(height(node) / (unit * 1.3));
    if (lines >= 3) {
      const bars = Array.from({ length: Math.min(lines, 10) }, (_, i) => `<i style="width:${[100, 92, 96, 70][i % 4]}%"></i>`);
      return `<div class="paragraph"><span class="sr">Paragraph</span>${bars.join("")}</div>`;
    }
    return height(node) > unit * 1.45 ? "<h2>Heading</h2>" : "<p>Text</p>";
  }
  return `<div class="card" style="${shape}"></div>`; // an empty box
}

// `frame` is the horizontal extent the node's margins and widths are measured against.
function render(node, frame, unit) {
  const style = `margin-left:${percent(node.x1 - frame.x1, width(frame))};width:${percent(width(node), width(frame))}`;
  if (node.direction) {
    const inner = node.direction === "row" ? rows(node, unit) : stack(node.items, node, unit);
    return `<div class="${node.direction}" style="${style}">${inner}</div>`;
  }
  const inner = node.children?.length
    ? `<div class="card">${stack([arrange(node.children)].flatMap((n) => (n.direction === "column" ? n.items : [n])), node, unit)}</div>`
    : leaf(node, unit);
  return `<div class="item" style="${style}">${inner}</div>`;
}

function stack(items, frame, unit) {
  let previous = null;
  return items
    .map((item) => {
      const gap = previous === null ? 0 : Math.min(item.y1 - previous, unit * 5);
      previous = item.y2;
      return render(item, frame, unit).replace('style="', `style="margin-top:${percent(Math.max(0, gap), width(frame))};`);
    })
    .join("\n");
}

function rows(node, unit) {
  let edge = node.x1;
  return node.items
    .map((item) => {
      const frame = { x1: edge, x2: node.x2 };
      edge = item.x2;
      const html = render(item, frame, unit);
      // Widths and gaps are shares of the whole row, not of what is left of it.
      return html.replace(/margin-left:[\d.]+%;width:[\d.]+%/, `margin-left:${percent(item.x1 - frame.x1, width(node))};width:${percent(width(item), width(node))}`);
    })
    .join("\n");
}

const median = (values) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];

export function toHtml(boxes, pageWidth, pageHeight) {
  const frame = bounds(boxes);
  const lines = boxes.filter((b) => b.name === "text" && height(b) < pageHeight * 0.1).map(height);
  const unit = lines.length ? median(lines) : Math.min(pageWidth, pageHeight) * 0.04;
  const tree = arrange(nest(boxes));
  const top = tree.direction === "column" ? tree.items : [tree];
  const max = pageHeight > pageWidth ? 440 : 1040;
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sketched page</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:24px 20px;font:16px/1.4 system-ui,sans-serif;color:#171a21;background:#fff}
main{max-width:${max}px;margin:0 auto}
.row{display:flex;align-items:flex-start}
.item>*,.row>*{min-width:0}
button,input,textarea,img{display:block;width:100%;min-height:34px;font:inherit;border-radius:8px}
button{border:0;background:#1640b8;color:#fff;font-weight:600;cursor:pointer;padding:0 6px}
button:hover{background:#0f2f8c}
input,textarea{border:1.5px solid #8b93a5;padding:8px 12px;resize:none}
img{object-fit:fill;height:auto}
h2,p{margin:0;white-space:nowrap;overflow:hidden}
h2{font-size:1.5rem;line-height:1.2}
.card{border:1px solid #d5d9e2;border-radius:12px;padding:12px 0;min-height:40px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.paragraph i{display:block;height:9px;margin:0 0 10px;border-radius:5px;background:#cfd4de}
@media (max-width:600px){.row{display:block}.row>*{width:100%!important;margin-left:0!important;margin-bottom:12px}}
</style>
</head>
<body>
<main>
${stack(top, frame, unit)}
</main>
</body>
</html>`;
}
