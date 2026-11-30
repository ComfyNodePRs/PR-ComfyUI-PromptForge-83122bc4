import { app } from "../../scripts/app.js";

// Ctrl+V for the nodes and picker windows that take media. The browser's paste event also works on a plain http page,
// where the clipboard API behind a Paste button does not exist.
const windows = [];
let hovered = null;

// an open picker window takes the paste before any node; returns the call that unregisters it
export function pasteWindow(kinds, take) {
  const entry = { kinds, take };
  windows.push(entry);
  return () => { const index = windows.indexOf(entry); if (index >= 0) windows.splice(index, 1); };
}

// a node takes the paste while the pointer is over its panel, or while it is the one selected node
export function pasteNode(node, panel, kinds, take) {
  node.promptforgePaste = { kinds, take };
  panel.addEventListener("pointerenter", () => { hovered = node; });
  panel.addEventListener("pointerleave", () => { if (hovered === node) hovered = null; });
}

export async function readClipboard(kinds) {
  if (!navigator.clipboard?.read) throw new Error("This button needs an https page. Press Ctrl+V with the pointer over this node.");
  for (const item of await navigator.clipboard.read()) {
    const type = item.types.find((value) => kinds.some((kind) => value.startsWith(`${kind}/`)));
    if (type) return new File([await item.getType(type)], `clipboard-${Date.now()}.${type.split("/")[1].replace("jpeg", "jpg")}`, { type });
  }
  throw new Error(`Clipboard has no ${kinds.join(" or ")}.`);
}

function target() {
  if (windows.length) return windows[windows.length - 1];
  if (hovered && hovered.graph === app.canvas?.graph) return hovered.promptforgePaste;
  const selected = Object.values(app.canvas?.selected_nodes || {});
  return selected.length === 1 ? selected[0].promptforgePaste : null;
}

// captured so that ComfyUI does not also make a new Load Image node from the same paste; text pastes pass through
document.addEventListener("paste", async (event) => {
  const found = target();
  const files = [...(event.clipboardData?.files || [])].filter((file) => found?.kinds.some((kind) => file.type.startsWith(`${kind}/`)));
  if (!files.length) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  try { await found.take(files); } catch (error) { window.alert(`Paste failed: ${error.message}`); }
}, true);
