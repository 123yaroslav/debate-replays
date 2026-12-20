'use strict';

// The page already contains all estimates. Switching units changes only the
// printed values, so the lengths always compare rates on a common scale.
const chart = document.getElementById('switches');
const view = chart.querySelector('.view');
view.hidden = false;
for (const button of view.querySelectorAll('button')) {
  button.addEventListener('click', () => {
    chart.classList.toggle('numbers', button.dataset.view === 'counts');
    for (const item of view.querySelectorAll('button')) {
      item.setAttribute('aria-pressed', String(item === button));
    }
  });
}

const copy = document.getElementById('copy-btn');
copy.hidden = false;
copy.addEventListener('click', async () => {
  const bib = document.getElementById('bib');
  const status = copy.querySelector('span');
  try {
    await navigator.clipboard.writeText(bib.textContent);
    status.textContent = 'Copied';
  } catch {
    // The .bib download remains available when the clipboard is blocked.
    bib.hidden = false;
    const range = document.createRange();
    range.selectNodeContents(bib);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    status.textContent = 'Text selected';
  }
  setTimeout(() => { status.textContent = 'Copy BibTeX'; }, 2500);
});
