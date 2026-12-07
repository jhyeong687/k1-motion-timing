"use strict";

const el = id => document.getElementById(id);
let selected;

function render(data) {
  const direction = el("direction").value;
  const offset = el("clock").value;
  const metric = Number(el("metric").value);
  const table = document.createElement("table");
  table.className = "matrix";
  table.setAttribute("aria-label", "Observed outcome rates by impulse and onset");
  const head = table.createTHead().insertRow();
  const first = document.createElement("th");
  first.scope = "col";
  first.textContent = "m/s";
  head.append(first);
  data.times.forEach(time => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = time.toFixed(2);
    head.append(th);
  });
  const tbody = table.createTBody();
  data.doses.forEach(dose => {
    const row = tbody.insertRow();
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = dose.toFixed(1);
    row.append(th);
    data.ticks.forEach((tick, index) => {
      const td = row.insertCell();
      const item = data.cells[[direction, offset, tick, dose].join("|")];
      if (!item || item[0] === 0) {
        td.textContent = "—";
        return;
      }
      const pct = Math.round(100 * item[metric] / item[0]);
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", `${data.times[index].toFixed(2)} seconds, ${dose} meters per second, ${pct} percent`);
      button.textContent = pct + "%";
      button.style.backgroundColor = `rgba(0, 109, 159, ${0.065 + 0.79 * pct / 100})`;
      if (pct > 63) button.style.color = "white";
      button.addEventListener("click", () => {
        if (selected) selected.setAttribute("aria-pressed", "false");
        selected = button;
        button.setAttribute("aria-pressed", "true");
        const [n, acute, late, unrejoined, rejoin] = item;
        el("cell").textContent = `Onset ${data.times[index].toFixed(2)} s · ${dose.toFixed(1)} m/s · ${n} paired scenes. ${acute} acute falls, ${late} late falls, ${unrejoined} remained upright without rejoin, ${rejoin} terminal rejoins.`;
      });
      td.append(button);
    });
  });
  selected = null;
  el("grid").replaceChildren(table);
  el("cell").textContent = "Select a cell to inspect its outcome counts.";
}

fetch("assets/explorer.json")
  .then(response => {
    if (!response.ok) throw Error(String(response.status));
    return response.json();
  })
  .then(data => {
    ["direction", "clock", "metric"].forEach(id => el(id).addEventListener("change", () => render(data)));
    render(data);
  })
  .catch(() => {
    el("cell").textContent = "Explorer data could not be loaded. Use the static results or CSV download.";
  });
