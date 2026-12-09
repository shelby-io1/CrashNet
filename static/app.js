"use strict";

const $ = (selector) => document.querySelector(selector);
const tabs = [...document.querySelectorAll("nav a")];

function showPage() {
  const active = tabs.find((tab) => tab.hash === location.hash) || tabs[0];
  for (const tab of tabs) {
    $(tab.hash).hidden = tab !== active;
    if (tab === active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
}

window.addEventListener("hashchange", showPage);
showPage();

function connectChart(select, image, suffix, description) {
  if (!select) return;
  select.addEventListener("change", () => {
    image.src = ["/plots/", select.value, "_", suffix, ".png"].join("");
    image.alt = [select.selectedOptions[0].textContent, description].join(" ");
  });
}

connectChart($("#matrix-model"), $("#matrix-img"), "confusion", "confusion matrix with counts and row percentages");
connectChart($("#curve-model"), $("#curve-img"), "history", "training and validation loss, macro F1 and accuracy");

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function percentage(value) {
  return (value * 100).toFixed(1) + "%";
}

if ($("#schema")) {
  const schema = JSON.parse($("#schema").textContent);
  const form = $("#scenario");
  const presets = [...document.querySelectorAll(".preset")];
  const results = $("#result-cards");
  const status = $("#result-status");
  const summary = $("#scenario-summary");
  const resultMode = $("#result-mode");
  const predict = $("#predict");
  const compare = $("#compare");
  let requestId = 0;
  let activeRequest;
  let hasResults = false;

  function timeString(value) {
    return [Math.floor(value / 60), value % 60].map((part) => String(part).padStart(2, "0")).join(":");
  }

  function readField(field) {
    const value = form.elements[field.name].value;
    if (field.kind === "time") {
      const [hour, minute] = value.split(":").map(Number);
      return hour * 60 + minute;
    }
    return field.allowed_values ? field.allowed_values[Number(value)] : Number(value);
  }

  function syncRangeOutputs() {
    for (const field of schema.features.filter((item) => item.kind === "range")) {
      const control = form.elements[field.name];
      control.nextElementSibling.value = readField(field) + " " + field.unit;
      control.setAttribute("aria-valuetext", control.nextElementSibling.value);
    }
  }

  function showNotice(message, error = false) {
    status.textContent = message;
    status.hidden = !message;
    status.classList.toggle("error", error);
  }

  function applyValues(values, selectedPreset) {
    for (const field of schema.features) {
      const value = values[field.name] ?? field.default;
      const control = form.elements[field.name];
      if (field.kind === "time") control.value = timeString(value);
      else if (field.allowed_values) control.value = field.allowed_values.indexOf(value);
      else control.value = value;
    }
    presets.forEach((button, index) => button.setAttribute("aria-pressed", index === selectedPreset));
    syncRangeOutputs();
  }

  function predictionCard(prediction) {
    const severity = prediction.severity.toLowerCase();
    const article = element("article", "prediction");
    article.append(element("h3", "prediction-model", prediction.model_name));

    const banner = element("div", "result-banner " + severity);
    const badge = element("div", "severity-result");
    badge.append(element("span", "meta-label", "Predicted severity"), element("strong", "", prediction.severity));
    const confidence = element("div", "confidence");
    confidence.append(element("strong", "", percentage(prediction.confidence)),
                      element("span", "meta-label", "Model confidence"));
    banner.append(badge, confidence);
    article.append(banner, element("h4", "section-label", "Class probabilities"));

    for (const item of [...schema.classes].reverse()) {
      const score = prediction.probabilities[item.label];
      const row = element("div", "probability " + item.label.toLowerCase());
      const meter = element("progress");
      meter.max = 1;
      meter.value = score;
      meter.setAttribute("aria-label", item.label + " probability");
      row.append(element("span", "prob-label", item.label), meter, element("b", "", percentage(score)));
      article.append(row);
    }

    const drivers = element("section", "drivers");
    drivers.append(element("h4", "section-label", "Scenario risk drivers"));
    if (prediction.drivers.length) {
      const list = element("ul");
      for (const driver of prediction.drivers) {
        const li = element("li");
        const label = element("span");
        label.append(element("strong", "", driver.value), element("small", "", driver.feature + " · vs " + driver.reference));
        li.append(label, element("b", "delta", "+" + (driver.score_delta * 100).toFixed(1) + " pp"));
        list.append(li);
      }
      drivers.append(list, element("p", "", "Change in combined Serious and Fatal score when each input is compared with Urban Daylight Minor."));
    } else {
      drivers.append(element("p", "", "No changed input raised the combined Serious and Fatal score by at least 0.5 points versus the corresponding Urban Daylight Minor input."));
    }
    article.append(drivers);
    return article;
  }

  async function run(model) {
    if (!form.reportValidity()) return;
    activeRequest?.abort();
    activeRequest = new AbortController();
    const current = ++requestId;
    const values = Object.fromEntries(schema.features.map((field) => [field.name, readField(field)]));
    predict.disabled = compare.disabled = true;
    results.setAttribute("aria-busy", "true");
    results.classList.add("stale");
    showNotice("Running inference…");
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        signal: activeRequest.signal,
        body: JSON.stringify({model, values})
      });
      const data = await response.json();
      if (current !== requestId) return;
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : "Check the scenario values and try again.");
      }
      results.replaceChildren(...data.predictions.map(predictionCard));
      const pairs = data.scenario.flatMap(({label, value}) => [element("dt", "", label), element("dd", "", value)]);
      $("#scenario-values").replaceChildren(...pairs);
      summary.hidden = false;
      resultMode.textContent = model === "all" ? `${data.predictions.length}-model comparison` : "Live inference";
      hasResults = true;
      results.classList.remove("stale");
      showNotice("");
    } catch (error) {
      if (current === requestId && error.name !== "AbortError") showNotice(error.message, true);
    } finally {
      if (current === requestId) {
        predict.disabled = compare.disabled = false;
        results.setAttribute("aria-busy", "false");
      }
    }
  }

  function markEdited() {
    activeRequest?.abort();
    requestId++;
    predict.disabled = compare.disabled = false;
    results.setAttribute("aria-busy", "false");
    results.classList.toggle("stale", hasResults);
    showNotice("Scenario changed. Run a prediction to update the results.");
    presets.forEach((button) => button.setAttribute("aria-pressed", "false"));
  }

  presets.forEach((button, index) => button.addEventListener("click", () => {
    applyValues(schema.presets[index].values, index);
    run(form.elements.model.value);
  }));

  form.addEventListener("input", () => {
    syncRangeOutputs();
    markEdited();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    run(form.elements.model.value);
  });
  form.elements.model.addEventListener("change", () => run(form.elements.model.value));
  compare.addEventListener("click", () => run("all"));
  applyValues(schema.presets[0].values, 0);
  run(form.elements.model.value);
}

