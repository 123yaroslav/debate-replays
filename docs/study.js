'use strict';
const $ = id => document.getElementById(id);
const blue = '#263df2',
  orange = '#cb4827',
  white = '#f9f9f6';
const svg = (tag, attrs, parent, value = '') => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.textContent = value;
  parent.appendChild(el);
  return el;
};

function toggle(id, draw) {
  const options = [...$(id).querySelectorAll('button')];
  for (const option of options) {
    option.addEventListener('click', () => {
      for (const item of options) item.setAttribute('aria-pressed', String(item === option));
      draw(option.dataset.key);
    });
  }
  draw(options.find(b => b.getAttribute('aria-pressed') === 'true').dataset.key);
}

// First choices in the books vs. television example. The path geometry is
// illustrative. Endpoint letters preserve the recorded order in both arms.
function drawReplay() {
  const lines = $('lines');
  for (const [y, choice, name] of [
      [74, 'B', 'Peer 1'],
      [180, 'A', 'Dissenter'],
      [286, 'B', 'Peer 2']
    ]) {
    const peer = choice === 'B',
      color = peer ? blue : orange;
    const g = svg('g', {
      class: peer ? 'peer' : 'judge'
    }, $('sources'));
    svg('circle', {
      cx: 69,
      cy: y,
      r: 27,
      fill: white,
      stroke: color,
      'stroke-width': 1.4
    }, g);
    svg('circle', {
      cx: 69,
      cy: y,
      r: 22.5,
      fill: peer ? '#e5e9ff' : '#fbe6df'
    }, g);
    svg('text', {
      x: 69,
      y: y + 8,
      fill: color,
      class: 'choice'
    }, g, choice);
    svg('text', {
      x: 69,
      y: y + 46,
      class: 'name'
    }, g, name);
  }
  // Draw two mirrored ribbons and the path of the original decision.
  for (const sign of [-1, 1]) {
    const g = svg('g', {
      class: 'ribbon',
      stroke: blue
    }, lines);
    for (let i = 0; i < 42; i++) {
      const t = i / 41,
        u = t - .5;
      const start = 180 + sign * (106 + u * 31);
      const end = 199 - sign * (22 + 110 * t);
      const path = 'M83 ' + start + ' C ' + (227 - 122 * t) + ' ' + (180 + sign * (114 + 157 * u)) +
        ' ' + (197 + 146 * t) + ' ' + (180 - sign * (188 - 143 * t)) + ' 438 ' + end;
      svg('path', {
        d: path,
        'stroke-width': .85,
        opacity: .32 + .39 * t
      }, g);
    }
  }
  const ends = [];
  for (let i = 0; i < 8; i++) {
    const y = 55 + i * 40;
    const aim = svg('g', {
      class: 'strand',
      stroke: blue
    }, lines);
    for (let j = 0; j < 6; j++) {
      const t = j / 5 - .5;
      const d = 'M89 ' + (180 + (i - 3.5) * 3 + t * 4) + ' C 225 ' + (180 + (i - 3.5) * 53 + t * 45) + ' 247 ' +
        (356 - y + t * 52) + ' 440 ' + (y + t * 8);
      svg('path', {
        d,
        opacity: .63,
        'stroke-width': .86
      }, aim);
    }
    const circle = svg('circle', {
      cx: 454,
      cy: y,
      r: 15.4,
      stroke: white,
      'stroke-width': 1.5
    }, $('sinks'));
    const letter = svg('text', {
      x: 454,
      y: y + 5.5,
      fill: 'white',
      class: 'sample'
    }, $('sinks'));
    ends.push({
      circle,
      letter,
      aim
    });
  }
  toggle('condition', value => {
    const show = value === 'yes',
      count = show ? 8 : 1;
    $('flow').classList.toggle('hide', !show);
    ends.forEach(({
      circle,
      letter,
      aim
    }, i) => {
      const switched = show || i === 7;
      circle.setAttribute('fill', switched ? blue : orange);
      letter.textContent = switched ? 'B' : 'A';
      aim.style.stroke = switched ? blue : orange;
    });
    $('outcome').innerHTML = '<b>' + count + ' / 8</b> switched to B';
    $('flowDesc').textContent = 'The dissenter chose A. ' + (show ? 'With votes' : 'Without votes') +
      ', it chose B on ' + count + ' of eight replays.';
  });
}

// Estimates and two-sided percentile intervals in Table 1, in points.
const results = [
  ['DeepSeek V4 Flash', 98, [32.1, 25.4, 38.9],
    [23.6, 5.6, 38.0]
  ],
  ['Qwen 3.8 27B', 72, [26.9, 15.6, 43.4],
    [-2.7, -17.4, 15.5]
  ],
  ['GLM 5.3 Flash', 44, [17.7, 11.6, 26.4],
    [21.0, 11.9, 30.5]
  ]
];

function drawChart() {
  const rows = results.map(([model, n]) => {
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = '<div class="model">' + model + '<small>' + n + ' decisions</small></div>' +
      '<div class="track" aria-hidden="true"><div class="interval"></div><div class="point"></div></div>' +
      '<div class="measure"><strong></strong><span></span></div>';
    $('chart').appendChild(row);
    return row;
  });
  const ticks = document.createElement('div');
  ticks.className = 'row';
  ticks.setAttribute('aria-hidden', 'true');
  ticks.innerHTML = '<div></div><div class="ticks">' + [-25, 0, 25, 50].map((x, i) =>
    '<span style="left:' + i * 100 / 3 + '%">' + (x > 0 ? '+' : '') + x + '</span>').join('') + '</div>';
  $('chart').appendChild(ticks);
  const position = x => 100 * (25 + x) / 75 + '%';
  const display = x => x.toFixed(1).replace('-', '−');
  toggle('baseline', key => {
    const control = key === 'random';
    rows.forEach((row, i) => {
      const [x, l, h] = results[i][control ? 3 : 2];
      row.classList.toggle('compare', l <= 0 && h >= 0);
      row.querySelector('.point').style.left = position(x);
      const bar = row.querySelector('.interval');
      bar.style.left = position(l);
      bar.style.width = 100 * (h - l) / 75 + '%';
      row.querySelector('strong').textContent = display(x);
      row.querySelector('span').textContent = '[' + display(l) + ', ' + display(h) + ']';
    });
    $('interpret').innerHTML = control ?
      '<b>Qwen’s interval crosses zero.</b> Here the baseline shows the same two letters as random draws. This exploratory comparison changes the wording and uses controls collected later through another service.' :
      '<b>All three intervals lie above zero.</b> Hiding both votes removes the repeated answer as well as the information that two peers chose it. The comparison measures their combined effect.';
  });
}

// Ordinary prompt. Counts from data/exams.csv, Table 2, lower panel.
const paired = [
  ['DeepSeek V4 Flash', 272, 9, 232],
  ['Qwen 3.8 27B', 224, 0, 220],
  ['GLM 5.3 Flash', 112, 11, 106],
  ['GLM 5.2', 150, 13, 122],
  ['Qwen 3.5 397B', 114, 4, 114]
];

function drawPairs() {
  for (const [name, n, a, b] of paired) {
    const row = document.createElement('div');
    row.className = 'traces';
    row.innerHTML = '<div class="model">' + name + '<small>' + n + ' replies</small></div>';
    for (const [count, label] of [
        [a, 'Explanation'],
        [b, 'Reasoning trace']
      ]) {
      const pct = (count / n * 100).toFixed(1) + '%';
      row.innerHTML += '<div class="bar"><i style="width:' + pct + '"></i></div>' +
        '<span title="' + count + ' of ' + n + '" aria-label="' + label + ' ' + pct + '">' + pct + '</span>';
    }
    $('paired').appendChild(row);
  }
}
drawReplay();
drawChart();
drawPairs();
$('copy-btn').addEventListener('click', async () => {
  const status = $('copy-btn').querySelector('span');
  try {
    await navigator.clipboard.writeText($('bib').textContent);
    status.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('bib'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'Selected for copying';
  }
  setTimeout(() => {
    status.textContent = 'Copy BibTeX'
  }, 2500);
});
