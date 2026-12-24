(() => {
    const $ = id => document.getElementById(id);

    const filter = $("challenge-filter");
    const disease = $("challenge-disease");
    const sampleSelect = $("challenge-sample");
    const gallery = $("challenge-gallery");
    const results = $("challenge-results");
    const summary = $("challenge-summary");
    const status = $("challenge-status");

    if (!filter) return;

    const models = {
        efficientnet_b0: "EfficientNetB0",
        mobilenet_v2: "MobileNetV2",
        abcl_adaptive: "ABCL Adaptive"
    };

    const methodNames = {
        original_efficientnet: "Original EfficientNetB0",
        original_mobilenet: "Original MobileNetV2",
        baseline: "Fine-tuned baseline",
        augmentation: "Augmentation",
        fixed: "Fixed consistency",
        matched_fixed: "Matched fixed",
        adaptive: "ABCL Adaptive",
        permuted: "Permuted control"
    };

    const pretty = value =>
        value.replace(/_+/g, " ").trim();

    const pct = value =>
        (value * 100).toFixed(2) + "%";

    let data;
    let currentBackground = "original";

    function node(tag, text, className) {
        const el = document.createElement(tag);

        if (text !== undefined) el.textContent = text;
        if (className) el.className = className;

        return el;
    }

    function option(select, value, text) {
        const el = node("option", text);
        el.value = value;
        select.append(el);
    }

    function filteredSamples() {
        return data.samples.filter(s => {
            if (filter.value === "wins")
                return s.win_backgrounds.length > 0;

            if (filter.value === "failures")
                return s.failure_backgrounds.length > 0;

            return true;
        });
    }

    function updateDiseases() {
        const samples = filteredSamples();

        disease.replaceChildren();

        option(disease, "all", "All diseases");

        [...new Set(samples.map(s => s.class))]
            .sort()
            .forEach(c => option(disease, c, pretty(c)));

        updateSamples();
    }

    function updateSamples() {
        const samples = filteredSamples().filter(s =>
            disease.value === "all" ||
            s.class === disease.value
        );

        sampleSelect.replaceChildren();

        samples.forEach((s, i) => {
            option(
                sampleSelect,
                s.id,
                `${i + 1}. ${pretty(s.class)}`
            );
        });

        status.textContent =
            `${samples.length} matching held-out cases.`;

        chooseBackground();
        render();
    }

    function currentSample() {
        return data.samples.find(
            s => s.id === sampleSelect.value
        );
    }

    function chooseBackground() {
        const s = currentSample();

        currentBackground = "original";

        if (!s) return;

        if (filter.value === "wins")
            currentBackground =
                s.win_backgrounds[0] || "original";

        if (filter.value === "failures")
            currentBackground =
                s.failure_backgrounds[0] || "original";
    }

    function render() {
        const s = currentSample();

        gallery.replaceChildren();
        results.replaceChildren();

        if (!s) return;

        gallery.append(
            node("p", `Ground truth: ${pretty(s.class)}`,
                "challenge-truth")
        );

        const grid = node("div", undefined, "challenge-gallery-grid");

        data.backgrounds.forEach(kind => {
            const button = node("button", undefined, "challenge-image");
            button.type = "button";

            button.classList.toggle(
                "selected",
                kind === currentBackground
            );

            button.setAttribute(
                "aria-pressed",
                String(kind === currentBackground)
            );

            const img = node("img");

            img.src = "/challenge-images/" +
                encodeURIComponent(s.images[kind]);

            img.alt = pretty(s.class) + " - " + kind;
            img.loading = "lazy";

            button.append(img, node("span", kind));

            button.addEventListener("click", () => {
                currentBackground = kind;
                render();
            });

            grid.append(button);
        });

        gallery.append(grid);

        results.append(
            node("h3", `Selected background: ${currentBackground}`)
        );

        const cards = node("div", undefined, "challenge-model-grid");

        Object.entries(models).forEach(([id, label]) => {
            const original = s.predictions[id].original;
            const p = s.predictions[id][currentBackground];

            const card = node("article", undefined, "challenge-model");

            card.append(
                node("h4", label),
                node("p", pretty(p.disease)),
                node("strong",
                    p.correct ? "Correct prediction" : "Incorrect prediction",
                    p.correct ? "challenge-correct" : "challenge-wrong"
                ),
                node("p", `Confidence: ${pct(p.confidence)}`),
                node("p", `True-class probability: ${pct(p.true_probability)}`),
                node("small",
                    `Original: ${pretty(original.disease)}`
                )
            );

            const bar = node("progress");
            bar.max = 100;
            bar.value = p.true_probability * 100;

            card.append(bar);
            cards.append(card);
        });

        results.append(cards);
    }

    function renderSummary() {
        summary.replaceChildren();

        const rows = [...data.research_summary].sort(
            (a, b) => b.modified_accuracy_mean -
                      a.modified_accuracy_mean
        );

        rows.forEach(row => {
            const item = node("div", undefined, "challenge-summary-row");

            item.append(
                node("strong", methodNames[row.method]),
                node("span",
                    `${pct(row.modified_accuracy_mean)} +/- ` +
                    `${(row.modified_accuracy_std * 100).toFixed(2)} pp`
                )
            );

            const bar = node("progress");
            bar.max = 100;
            bar.value = row.modified_accuracy_mean * 100;

            item.append(bar);

            item.append(
                node("small",
                    `Accuracy drop: ${(row.accuracy_drop_mean * 100).toFixed(2)} pp` +
                    ` | Flip rate: ${pct(row.flip_rate_mean)}` +
                    ` | BSS: ${row.mean_bss_mean.toFixed(4)}`
                )
            );

            summary.append(item);
        });
    }

    filter.addEventListener("change", updateDiseases);
    disease.addEventListener("change", updateSamples);

    sampleSelect.addEventListener("change", () => {
        chooseBackground();
        render();
    });

    fetch("/background-challenge")
        .then(response => {
            if (!response.ok)
                throw new Error("Challenge data unavailable");

            return response.json();
        })
        .then(payload => {
            data = payload;

            filter.options[0].textContent =
                `ABCL retention wins (${data.case_counts.adaptive_retention_wins})`;

            filter.options[1].textContent =
                `ABCL failure cases (${data.case_counts.adaptive_failures})`;

            filter.options[2].textContent =
                `All test cases (${data.samples.length})`;

            updateDiseases();
            renderSummary();
        })
        .catch(error => {
            status.textContent = error.message;
        });
})();
