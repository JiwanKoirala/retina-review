"use strict";

const report = window.RETINA_REVIEW;
const byId = (id) => document.getElementById(id);
const pct = (value) => `${(value * 100).toFixed(1)}%`;
const count = (value) => value.toLocaleString("en-US");

if (report) {
  setup(report);
} else {
  byId("missing").hidden = false;
}

function setup({labels, shortLabels, policy, rows, columns, summary}) {
  const slider = byId("slider");
  const marker = byId("marker");
  const atlas = new Image();
  atlas.src = "assets/test-atlas.png";
  const scores = rows.map(([label, prediction, score], id) => ({id, label, prediction, score}));
  // Include the exact saved threshold among one-tenth-percentage-point steps.
  const thresholds = [...new Set([...Array.from({length: 1001}, (_, i) => i / 1000), policy.threshold])]
    .sort((a, b) => a - b);
  // The final endpoint can defer even scores that rounded to exactly 1.
  if (scores.some(({score}) => score === 1)) thresholds.push(Infinity);
  const referenceIndex = thresholds.indexOf(policy.threshold);
  slider.max = thresholds.length - 1;
  marker.style.setProperty("--position", referenceIndex / Number(slider.max));
  byId("reference").textContent = `Validation selected ${(policy.threshold * 100).toFixed(3)}% to aim for 90% coverage. The slider explores the held-out test set.`;
  byId("baseline").textContent = `Predict-all baseline ${pct(summary.baselineAccuracy)}`;

  const headings = ["Correct automatic label", "Incorrect automatic label", "Deferred for review"];
  const cards = headings.map((heading) => createCard(heading, labels, atlas, columns));
  const classRows = labels.map((label, i) => {
    const row = byId("class-rows").insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = shortLabels[i];
    heading.title = label;
    row.append(heading);
    const accepted = row.insertCell();
    const coverage = row.insertCell();
    const fill = document.createElement("span");
    const value = document.createElement("span");
    fill.className = "fill";
    coverage.className = "coverage-cell";
    coverage.append(fill, value);
    return {accepted, fill, value};
  });
  const totals = labels.map((_, i) => scores.filter(({label}) => label === i).length);

  function render() {
    const threshold = thresholds[Number(slider.value)];
    const label = Number.isFinite(threshold) ? `${(threshold * 100).toFixed(3)}%` : "Defer all";
    byId("score").textContent = label;
    slider.setAttribute("aria-valuetext", label);
    const groups = [[], [], []];
    const classAccepted = labels.map(() => 0);
    let missed = 0;
    for (const item of scores) {
      const correct = item.label === item.prediction;
      if (item.score >= threshold) {
        classAccepted[item.label]++;
        groups[correct ? 0 : 1].push(item);
      } else {
        if (!correct) missed++;
        groups[2].push(item);
      }
    }
    const [correct, incorrect, deferred] = groups.map((group) => group.length);
    const accepted = correct + incorrect;
    byId("coverage").textContent = pct(accepted / scores.length);
    byId("accepted").textContent = `${count(accepted)} of ${count(scores.length)} images`;
    byId("accuracy").textContent = accepted ? pct(correct / accepted) : "Unavailable";
    byId("deferred").textContent = count(deferred);
    byId("deferred-detail").textContent = `${count(missed)} wrong and ${count(deferred - missed)} right before deferral`;
    cards.forEach((card, i) => card(groups[i]));
    classRows.forEach(({accepted, value, fill}, i) => {
      accepted.textContent = `${count(classAccepted[i])} / ${count(totals[i])}`;
      const fraction = totals[i] ? classAccepted[i] / totals[i] : 0;
      value.textContent = pct(fraction);
      fill.style.width = pct(fraction);
    });
  }
  function reset() {
    slider.value = referenceIndex;
    render();
  }
  byId("reset").addEventListener("click", reset);
  slider.addEventListener("input", render);
  atlas.addEventListener("load", render);
  atlas.addEventListener("error", () => { byId("image-error").hidden = false; });
  byId("demo").hidden = false;
  reset();
}

function createCard(heading, labels, atlas, columns) {
  const card = byId("case-template").content.firstElementChild.cloneNode(true);
  byId("cards").append(card);
  const get = (selector) => card.querySelector(selector);
  const canvas = get("canvas");
  const context = canvas.getContext("2d");
  const previous = get(".previous");
  const next = get(".next");
  get("h3").textContent = heading;
  previous.setAttribute("aria-label", `Previous image in ${heading.toLowerCase()}`);
  next.setAttribute("aria-label", `Next image in ${heading.toLowerCase()}`);
  let items = [];
  let index = 0;

  function render() {
    const item = items[index];
    const empty = !item;
    canvas.hidden = empty;
    get(".empty").hidden = !empty;
    get(".case-data").hidden = empty;
    previous.disabled = empty || index === 0;
    next.disabled = empty || index === items.length - 1;
    get(".case-count").textContent = empty ? "0 images" : `${count(index + 1)} of ${count(items.length)}`;
    get(".image-id").textContent = empty ? "" : `Test #${String(item.id).padStart(3, "0")}`;
    if (empty) return;
    canvas.setAttribute("aria-label", `OCTMNIST test image ${item.id}`);
    if (atlas.complete && atlas.naturalWidth) {
      const x = (item.id % columns) * 28;
      const y = Math.floor(item.id / columns) * 28;
      context.drawImage(atlas, x, y, 28, 28, 0, 0, 28, 28);
    }
    get(".truth").textContent = labels[item.label];
    get(".prediction").textContent = labels[item.prediction];
    get(".confidence").textContent = pct(item.score);
  }
  previous.addEventListener("click", () => { index--; render(); });
  next.addEventListener("click", () => { index++; render(); });
  return (group) => {
    const selected = items[index]?.id;
    items = group;
    index = Math.max(0, items.findIndex(({id}) => id === selected));
    render();
  };
}
