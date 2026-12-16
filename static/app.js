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
    image.src = ["/plots/", select.value, "_", suffix, ".png?v=", Date.now()].join("");
    image.alt = [select.selectedOptions[0].textContent, description].join(" ");
  });
}

connectChart($("#matrix-model"), $("#matrix-img"), "confusion", "confusion matrix with counts and row percentages");
connectChart($("#curve-model"), $("#curve-img"), "history", "training and validation curves");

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
    const control = form.elements[field.name];
    const value = control.value;
    if (field.kind === "time") return value;
    if (field.kind === "select") return value;
    if (field.allowed_values) return field.allowed_values[Number(value)];
    const n = Number(value);
    return Number.isFinite(n) ? n : value;
  }

  function syncRangeOutputs() {
    for (const field of schema.features.filter((item) => item.kind === "range")) {
      const control = form.elements[field.name];
      if (!control || !control.nextElementSibling) continue;
      control.nextElementSibling.value = readField(field) + " " + (field.unit || "");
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
      if (!control) continue;
      if (field.kind === "time") control.value = typeof value === "string" ? value : timeString(value);
      else if (field.kind === "select") control.value = String(value);
      else if (field.allowed_values) control.value = Math.max(0, field.allowed_values.indexOf(value));
      else control.value = value;
    }
    presets.forEach((button, index) => button.setAttribute("aria-pressed", index === selectedPreset));
    syncRangeOutputs();
  }

  function predictionCard(prediction) {
    const severity = prediction.severity.toLowerCase().replace(/\s+/g, "-");
    const article = element("article", "prediction");
    article.append(element("h3", "prediction-model", prediction.model_name || prediction.model));

    const banner = element("div", "result-banner " + severity);
    const badge = element("div", "severity-result");
    badge.append(element("span", "meta-label", "Predicted severity"), element("strong", "", prediction.severity));
    const confidence = element("div", "confidence");
    confidence.append(element("strong", "", percentage(prediction.confidence)),
                      element("span", "meta-label", "Model confidence"));
    banner.append(badge, confidence);
    article.append(banner, element("h4", "section-label", "Class probabilities"));

    for (const item of [...schema.classes].reverse()) {
      const score = (prediction.probabilities || {})[item.label] ?? 0;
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
    if (prediction.drivers && prediction.drivers.length) {
      const list = element("ul");
      for (const driver of prediction.drivers) {
        const li = element("li");
        const label = element("span");
        label.append(element("strong", "", driver.value), element("small", "", driver.feature + " vs " + driver.reference));
        li.append(label, element("b", "delta", (driver.score_delta >= 0 ? "+" : "") + (driver.score_delta * 100).toFixed(1) + " pp"));
        list.append(li);
      }
      drivers.append(list, element("p", "", "Change in combined Serious+Fatal score compared with the reference scenario."));
    } else {
      drivers.append(element("p", "", "Use class probabilities and benchmark metrics to interpret this prediction."));
    }
    article.append(drivers);
    if (prediction.latency_ms !== undefined) {
      article.append(element("p", "output-note", "Inference latency: " + Number(prediction.latency_ms).toFixed(2) + " ms"));
    }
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
    showNotice("Running inference...");
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        signal: activeRequest.signal,
        body: JSON.stringify({model, values})
      });
      const data = await response.json().catch(() => ({}));
      if (current !== requestId) return;
      if (!response.ok) {
        const detail = data && data.detail;
        const msg = typeof detail === "string" ? detail
          : Array.isArray(detail) ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : "Check the scenario values and try again.";
        throw new Error(msg);
      }
      results.replaceChildren(...(data.predictions || []).map(predictionCard));
      const pairs = (data.scenario || []).flatMap(({label, value}) => [element("dt", "", label), element("dd", "", String(value))]);
      $("#scenario-values").replaceChildren(...pairs);
      summary.hidden = false;
      resultMode.textContent = model === "all" ? `${(data.predictions || []).length}-model comparison` : "Live inference";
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
    applyValues((schema.presets[index] || {}).values || {}, index);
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
  // default to the first assignment baseline if present
  const modelSel = form.elements.model;
  if (modelSel && [...modelSel.options].some(o => o.value === 'mlp')) modelSel.value = 'mlp';
  if (schema.presets && schema.presets.length) applyValues(schema.presets[0].values || {}, 0);
  syncRangeOutputs();
  run(form.elements.model.value);
}

