import { initializeImageViewer } from './media-viewer.js';

const blocks = document.querySelectorAll('.post-content pre > code.language-d2');

function showPending(block) {
  const source = block.parentElement;
  const status = document.createElement('div');
  status.className = 'd2-status d2-status--pending';
  status.setAttribute('role', 'status');

  const icon = document.createElement('span');
  icon.className = 'd2-status__icon';
  icon.setAttribute('aria-hidden', 'true');
  const message = document.createElement('span');
  message.className = 'd2-status__message';
  message.textContent = '正在渲染 D2 图表…';
  status.append(icon, message);
  source.before(status);
  source.hidden = true;
  return { block, source, status, icon, message };
}

function showError({ source, status, icon, message }, text, error) {
  status.classList.replace('d2-status--pending', 'd2-status--error');
  icon.textContent = '!';
  message.textContent = text;
  source.hidden = false;
  console.error(text, error);
}

async function displayDiagram(engine, { block, source, status }, defaults) {
  const { diagram, renderOptions } = await engine.compile(`${defaults}\n${block.textContent}`);
  const svg = await engine.render(diagram, renderOptions);
  const root = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement;
  if (root.localName !== 'svg') throw new Error('D2 did not return SVG');
  const { width, height } = root.viewBox.baseVal;
  const image = new Image(Math.ceil(width), Math.ceil(height));
  image.alt = diagram.description || diagram.shapes.map(({ label }) => label).filter(Boolean).join('、') || 'D2 图表';
  // An image keeps SVG styles and active content out of the page DOM.
  image.src = `data:image/svg+xml,${encodeURIComponent(svg)}`;
  await image.decode();
  const figure = document.createElement('figure');
  figure.className = 'd2-diagram';
  figure.append(image);
  status.replaceWith(figure);
  source.remove();
  try {
    initializeImageViewer(image, { width: Math.ceil(width), height: Math.ceil(height) });
  } catch (error) {
    console.error('D2 图表查看器初始化失败。', error);
  }
}

async function renderDiagrams() {
  const pending = Array.from(blocks, showPending);
  let engine;
  let defaults;
  try {
    const [{ D2 }, response] = await Promise.all([
      import('https://cdn.jsdelivr.net/npm/@d2lang/d2@0.1.34/dist/browser/index.js'),
      fetch(new URL('./d2-defaults.d2', import.meta.url)),
    ]);
    if (!response.ok) throw new Error(`D2 defaults: HTTP ${response.status}`);
    defaults = await response.text();
    engine = new D2();
  } catch (error) {
    for (const entry of pending) showError(entry, 'D2 渲染器加载失败，下方为图表源码。', error);
    return;
  }

  try {
    for (const entry of pending) {
      try {
        await displayDiagram(engine, entry, defaults);
      } catch (error) {
        showError(entry, 'D2 图表渲染失败，下方为图表源码。', error);
      }
    }
  } finally {
    await engine.dispose();
  }
}

if (blocks.length) renderDiagrams().catch(console.error);
