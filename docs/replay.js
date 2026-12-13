"use strict";

const film = document.querySelector("#case-film");
const source = document.querySelector("#case-source");
const captions = document.querySelector("#case-captions");
const choiceLinks = [...document.querySelectorAll(".case-choice")];
const lookup = id => document.getElementById(id);
const colors = ["#93dfff", "#b7eedc"];
let active, activeId = "holdout", dataset, pendingSeek, nextFrame;

function renderSignal() {
  if (!active) return;
  const canvas = lookup("signal-chart");
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  const px = Math.round(width * ratio), py = Math.round(height * ratio);
  if (canvas.width !== px || canvas.height !== py) {
    canvas.width = px;
    canvas.height = py;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const left = 44, top = 12, right = width - 13, bottom = height - 23;
  const horizon = Math.max(...active.branches.map(branch => branch.end));
  const elapsed = Math.min(film.currentTime, horizon);
  const x = t => left + t / horizon * (right - left);
  const yMax = Math.ceil(Math.max(0.8, ...active.height.flat()) * 5) / 5;
  const y = v => bottom - v / yMax * (bottom - top);
  lookup("signal-clock").textContent = `+${elapsed.toFixed(2)} s`;
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "right";
  [0, yMax / 2, yMax].forEach(value => {
    ctx.fillStyle = "#b1c7d8";
    ctx.fillText(`${value.toFixed(1)} m`, left - 6, y(value) + 4);
    ctx.fillStyle = "#334c60";
    ctx.fillRect(left, y(value), right - left, 1);
  });
  ctx.fillStyle = "#b1c7d8";
  ctx.textAlign = "left";
  ctx.fillText("0 s", left, height - 5);
  ctx.textAlign = "center";
  ctx.fillText("1.20 s", x(dataset.acute_s), height - 5);
  ctx.textAlign = "right";
  ctx.fillText(`+${horizon.toFixed(2)} s`, right, height - 5);
  ctx.beginPath();
  ctx.strokeStyle = "#7891a7";
  ctx.setLineDash([3, 4]);
  ctx.moveTo(x(dataset.acute_s), top);
  ctx.lineTo(x(dataset.acute_s), bottom);
  ctx.stroke();
  ctx.setLineDash([]);
  active.height.forEach((points, index) => {
    const color = colors[index];
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.55;
    ctx.beginPath();
    points.forEach((value, tick) => {
      const at = x(tick * dataset.step_s);
      if (tick === 0) ctx.moveTo(at, y(value));
      else ctx.lineTo(at, y(value));
    });
    ctx.stroke();
    const fall = active.branches[index].fall;
    if (fall !== null) {
      const visit = Math.round(fall / dataset.step_s);
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(x(fall), y(points[visit]), 3.5, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
  ctx.fillStyle = "#edf8ff";
  ctx.fillRect(x(elapsed), top - 3, 1, bottom - top + 5);
  ctx.lineWidth = 1;
}

function refreshWhilePlaying() {
  renderSignal();
  if (!film.paused && !film.ended) nextFrame = requestAnimationFrame(refreshWhilePlaying);
}

function seekTo(time) {
  if (!film.readyState) {
    pendingSeek = time;
    film.load();
    return;
  }
  film.currentTime = time;
  renderSignal();
}

function eventButton(label, time) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", () => seekTo(time));
  return button;
}

function select(id, play = false) {
  active = dataset.cases[id];
  if (!active) return;
  if (id !== activeId) {
    film.pause();
    pendingSeek = undefined;
    source.src = `assets/${id}.mp4`;
    film.poster = `assets/${id}-poster.jpg`;
    captions.src = `assets/${id}.vtt`;
    film.load();
  }
  if (play) film.play().catch(() => {});
  activeId = id;
  choiceLinks.forEach(link => {
    if (link.dataset.case === id) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  lookup("case-stage").textContent = active.stage;
  lookup("case-title").textContent = active.title;
  lookup("case-description").textContent = active.description;
  lookup("case-status").textContent = `${active.title} 영상 선택됨`;
  lookup("case-facts").replaceChildren(...active.facts.map(([key,value]) => {
    const item = document.createElement("div");
    const label = document.createElement("dt"), measurement = document.createElement("dd");
    label.textContent = key;
    measurement.textContent = value;
    item.append(label, measurement);
    return item;
  }));
  lookup("case-outcomes").replaceChildren(...active.branches.map(({label, outcome}) => {
    const item = document.createElement("div");
    const name = document.createElement("span"), result = document.createElement("strong");
    name.textContent = label;
    result.textContent = outcome;
    item.append(name, result);
    return item;
  }));
  lookup("case-download").href = `assets/${id}.mp4`;
  lookup("event-buttons").replaceChildren(eventButton("외란 시작", 0), eventButton("+1.20초", dataset.acute_s),
    ...active.branches.flatMap((branch,index) => branch.fall === null ? [] :
      [eventButton(index === 0 ? "왼쪽 낙상" : "오른쪽 낙상", branch.fall)]));
  lookup("signal-a").textContent = active.branches[0].label;
  lookup("signal-b").textContent = active.branches[1].label;
  lookup("signal").hidden = false;
  lookup("film-controls").hidden = false;
  renderSignal();
}

film.addEventListener("loadedmetadata", () => {
  film.playbackRate = Number(lookup("speed").value);
  if (pendingSeek !== undefined) {
    const time = pendingSeek;
    pendingSeek = undefined;
    seekTo(time);
  }
});
film.addEventListener("play", () => {
  cancelAnimationFrame(nextFrame);
  refreshWhilePlaying();
});
film.addEventListener("pause", () => cancelAnimationFrame(nextFrame));
film.addEventListener("seeked", renderSignal);
lookup("speed").addEventListener("change", event => film.playbackRate = Number(event.target.value));
new ResizeObserver(renderSignal).observe(lookup("signal"));
const videos = [...document.querySelectorAll("video")];
videos.forEach(video => video.addEventListener("play", () => videos.forEach(other => {
  if (other !== video) other.pause();
})));

fetch("assets/replays.json")
  .then(response => {
    if (!response.ok) throw Error(String(response.status));
    return response.json();
  })
  .then(data => {
    dataset = data;
    choiceLinks.forEach(link => link.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      select(link.dataset.case, true);
      const url = new URL(window.location.href);
      url.searchParams.set("case", activeId);
      window.history.replaceState(null, "", url);
    }));
    const initial = new URL(window.location.href).searchParams.get("case");
    select(initial && Object.hasOwn(data.cases, initial) ? initial : "holdout");
  })
  .catch(() => { lookup("case-status").textContent = "영상 분석을 불러오지 못했습니다. 각 MP4는 열 수 있습니다."; });

const contents = [...document.querySelectorAll(".mast nav a")].filter(link => link.hash);
function highlightCurrent() {
  const line = Math.min(160, innerHeight * .25);
  const current = contents.filter(link => document.querySelector(link.hash)?.getBoundingClientRect().top <= line).pop();
  for (const link of contents) {
    if (link === current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", highlightCurrent, {passive:true});
window.addEventListener("resize", highlightCurrent);
highlightCurrent();
