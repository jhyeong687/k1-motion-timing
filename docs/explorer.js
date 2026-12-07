"use strict";

const el = id => document.getElementById(id);
let selected;

function render(data) {
  const direction = el("direction").value;
  const offset = el("clock").value;
  const metric = Number(el("metric").value);
  const table = document.createElement("table");
  table.className = "matrix";
  table.setAttribute("aria-label", "충격량과 외란 시점에 따른 결과 비율");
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
      button.setAttribute("aria-label", `${data.times[index].toFixed(2)} 초, ${dose} m/s, ${pct}%`);
      button.textContent = pct + "%";
      button.style.backgroundColor = `rgba(52, 133, 183, ${0.04 + 0.68 * pct / 100})`;
      button.style.color = "#102739";
      button.addEventListener("click", () => {
        if (selected) selected.setAttribute("aria-pressed", "false");
        selected = button;
        button.setAttribute("aria-pressed", "true");
        const [n, acute, late, unrejoined, rejoin] = item;
        el("cell").textContent = `외란 ${data.times[index].toFixed(2)}초 · ${dose.toFixed(1)} m/s · ${n}개 장면. 조기 낙상 ${acute}회, 지연 낙상 ${late}회, 낙상 없이 미복귀 ${unrejoined}회, 동작 복귀 ${rejoin}회.`;
      });
      td.append(button);
    });
  });
  selected = null;
  el("grid").replaceChildren(table);
  el("cell").textContent = "셀을 선택하면 실행별 판정 건수를 볼 수 있다.";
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
    el("cell").textContent = "탐색 데이터를 불러오지 못했다. 결과 그래프와 CSV에서 수치를 확인할 수 있다.";
  });
