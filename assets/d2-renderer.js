import { initializeImageViewer } from './media-viewer.js';

const blocks = document.querySelectorAll('pre > code.language-d2');

function showError(block, message, error) {
  const notice = document.createElement('p');
  notice.textContent = message;
  const source = block.parentElement;
  source.classList.remove('d2-pending');
  source.querySelector('.d2-placeholder')?.remove();
  source.before(notice);
  console.error(message, error);
}

async function displayDiagram(engine, block, defaults) {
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
  block.parentElement.replaceWith(figure);
  initializeImageViewer(image, { width: Math.ceil(width), height: Math.ceil(height) });
}

async function renderDiagrams() {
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
    for (const block of blocks) showError(block, 'D2 加载失败，以下为图表源码。', error);
    return;
  }

  try {
    for (const block of blocks) {
      try {
        await displayDiagram(engine, block, defaults);
      } catch (error) {
        showError(block, 'D2 图表渲染失败，以下为源码。', error);
      }
    }
  } finally {
    await engine.dispose();
  }
}

if (blocks.length) renderDiagrams().catch(console.error);
