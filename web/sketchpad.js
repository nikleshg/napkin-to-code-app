// A small drawing surface: pen, box, image placeholder and eraser, with undo.

export function createSketchpad(canvas, onChange) {
  const ctx = canvas.getContext("2d");
  const history = [];
  let tool = "pen";
  let start = null;
  let before = null;
  let dirty = false;

  function blank() {
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  const snapshot = () => ctx.getImageData(0, 0, canvas.width, canvas.height);

  function point(event) {
    const box = canvas.getBoundingClientRect();
    return [
      ((event.clientX - box.left) / box.width) * canvas.width,
      ((event.clientY - box.top) / box.height) * canvas.height,
    ];
  }

  function stroke(from, to) {
    ctx.strokeStyle = tool === "erase" ? "#fff" : "#1b1b1f";
    ctx.lineWidth = tool === "erase" ? 34 : 4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(...from);
    ctx.lineTo(...to);
    ctx.stroke();
  }

  function shape([x1, y1], [x2, y2]) {
    ctx.putImageData(before, 0, 0);
    ctx.strokeStyle = "#1b1b1f";
    ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (tool === "image") {
      stroke([x1, y1], [x2, y2]);
      stroke([x2, y1], [x1, y2]);
    }
  }

  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    before = snapshot();
    history.push(before);
    if (history.length > 40) history.shift();
    start = point(event);
    if (tool === "pen" || tool === "erase") stroke(start, start);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!start) return;
    const here = point(event);
    if (tool === "pen" || tool === "erase") {
      stroke(start, here);
      start = here;
    } else {
      shape(start, here);
    }
  });
  for (const type of ["pointerup", "pointercancel"]) {
    canvas.addEventListener(type, () => {
      if (!start) return;
      start = null;
      dirty = true;
      onChange();
    });
  }

  blank();
  return {
    setTool: (next) => (tool = next),
    isEmpty: () => !dirty,
    undo() {
      const last = history.pop();
      if (!last) return;
      ctx.putImageData(last, 0, 0);
      dirty = history.length > 0;
      onChange();
    },
    clear() {
      history.push(snapshot());
      blank();
      dirty = false;
      onChange();
    },
  };
}
