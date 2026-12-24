"use strict";

(() => {
    const $ = id => document.getElementById(id);

    const dataset = $("research-dataset");
    const crop = $("research-crop");
    const disease = $("research-class");
    const metric = $("research-metric");
    const controls = $("show-controls");

    let research = null;

    const labels = {
        original_efficientnet: "EfficientNetB0",
        original_mobilenet: "MobileNetV2",
        baseline: "Fine-tuned baseline",
        augmentation: "Background augmentation",
        fixed: "Fixed consistency",
        matched_fixed: "Matched fixed consistency",
        adaptive: "ABCL Adaptive",
        permuted: "Permuted sensitivity"
    };

    const mainModels = [
        "original_efficientnet",
        "original_mobilenet",
        "adaptive"
    ];

    function cropName(name) {
        return name.split("_")[0];
    }

    function pretty(name) {
        return name.replaceAll("_", " ")
            .replace(/\s+/g, " ").trim();
    }

    function options(element, values, format = x => x) {
        const previous = element.value;
        element.replaceChildren();

        for (const value of values) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = format(value);
            element.append(option);
        }

        if (values.includes(previous)) {
            element.value = previous;
        }
    }

    function currentClasses() {
        return research.datasets[dataset.value].classes;
    }

    function refreshCrops() {
        const names = Object.keys(currentClasses());
        const crops = [...new Set(names.map(cropName))].sort();

        options(crop, crops);
        refreshDiseases();
    }

    function refreshDiseases() {
        const names = Object.keys(currentClasses())
            .filter(name => cropName(name) === crop.value)
            .sort();

        options(disease, names, pretty);
        render();
    }

    function render() {
        if (!research) return;

        const source = research.datasets[dataset.value];
        const entry = source.classes[disease.value];

        if (!entry) return;

        const key = metric.value;
        const models = entry.models;
        const selected = controls.checked
            ? Object.keys(labels)
            : mainModels;

        const detail = $("research-detail");
        detail.textContent =
            pretty(disease.value) + " | " +
            models.adaptive.support + " test images | " +
            "Mean of 3 seeds";

        const bars = $("research-bars");
        bars.replaceChildren();

        for (const model of selected) {
            const values = models[model];
            if (!values) continue;

            const value = values[key] * 100;

            const row = document.createElement("div");
            row.className = "research-bar-row";

            if (model === "adaptive") {
                row.classList.add("adaptive-row");
            }

            const header = document.createElement("div");
            header.className = "research-bar-header";

            const name = document.createElement("span");
            name.textContent = labels[model];

            const score = document.createElement("strong");
            score.textContent = value.toFixed(2) + "%";

            if (key === "f1") {
                score.textContent += " +/- " +
                    (values.f1_std * 100).toFixed(2);
            }

            header.append(name, score);

            const track = document.createElement("div");
            track.className = "research-track";

            const fill = document.createElement("div");
            fill.className = "research-fill";
            fill.style.width = Math.max(0, Math.min(100, value)) + "%";

            track.append(fill);
            row.append(header, track);
            bars.append(row);
        }

        const delta = (
            models.adaptive[key] -
            models.original_efficientnet[key]
        ) * 100;

        const insight = $("research-insight");
        insight.replaceChildren();

        const heading = document.createElement("h3");
        heading.textContent = "ABCL vs. original EfficientNetB0";

        const score = document.createElement("strong");
        score.className = delta > 0.00001
            ? "positive"
            : delta < -0.00001 ? "negative" : "";

        score.textContent =
            (delta > 0 ? "+" : "") +
            delta.toFixed(2) + " percentage points";

        const note = document.createElement("p");
        note.textContent = delta > 0.00001
            ? "ABCL achieved a higher mean score for this class."
            : delta < -0.00001
                ? "The original baseline achieved a higher mean score."
                : "No observed difference in the mean score.";

        insight.append(heading, score, note);
    }

    async function init() {
        try {
            const response = await fetch("/research", {
                cache: "no-store"
            });

            if (!response.ok) {
                throw Error("Research results unavailable.");
            }

            research = await response.json();

            const summary = research.external_summary;
            const stats = document.querySelectorAll(
                ".research-stats article strong"
            );

            stats[0].textContent = summary.improved_vs_original;
            stats[1].textContent = summary.declined_vs_original;
            stats[2].textContent = summary.unchanged_vs_original;

            dataset.addEventListener("change", refreshCrops);
            crop.addEventListener("change", refreshDiseases);
            disease.addEventListener("change", render);
            metric.addEventListener("change", render);
            controls.addEventListener("change", render);

            refreshCrops();

        } catch (error) {
            $("research-detail").textContent = error.message;
        }
    }

    init();
})();
