
const el = id => document.getElementById(id);

const token = sessionStorage.getItem("token");

let experimentalResults = [];


async function api(path) {

    const response = await fetch(path, {
        headers: {
            Authorization: "Bearer " + token
        }
    });

    if (response.status === 401 ||
        response.status === 403) {

        location.href = "/app";

        throw new Error("Please login.");
    }

    const data = await response.json();

    if (!response.ok) {

        throw new Error(
            data.detail || "Request failed."
        );
    }

    return data;
}


function addText(parent, tag, text) {

    const node = document.createElement(tag);

    node.textContent = text;

    parent.appendChild(node);

    return node;
}


async function loadOverview() {

    const data = await api("/api/research/overview");

    el("statistics").replaceChildren();
    el("models").replaceChildren();

    for (const [label, count] of
        Object.entries(data.statistics)) {

        const card = document.createElement("div");

        card.className = "card";

        addText(card, "h2", count.toLocaleString());

        addText(card, "p", label);

        el("statistics").appendChild(card);
    }

    for (const model of data.models) {

        const card = document.createElement("div");

        card.className = "card";

        addText(card, "h3", model.name);

        addText(card, "p", model.type);

        el("models").appendChild(card);
    }
}


async function loadExperiments() {

    const experiments = await api(
        "/api/research/experiments"
    );

    el("experiments").replaceChildren();

    for (const item of experiments) {

        const card = document.createElement("div");

        card.className = "card";

        addText(
            card,
            "h3",
            "Experiment " + item.id + ": " + item.name
        );

        addText(card, "p", "Dataset: " + item.dataset);

        addText(card, "p", "Metrics: " + item.metrics);

        el("experiments").appendChild(card);
    }
}


function formatMetric(value) {

    if (value === null || value === undefined) {
        return "N/A";
    }

    return Number(value).toFixed(4);
}


async function loadResults() {

    try {

        experimentalResults = await api(
            "/api/research/results"
        );

        const container = el("results");

        container.replaceChildren();

        if (!experimentalResults.length) {

            addText(
                container,
                "p",
                "No experimental results yet. " +
                "Run the research experiments first."
            );

            el("performance").textContent =
                "Performance graphs will appear " +
                "after experiments are completed.";

            return;
        }

        const table = document.createElement("table");

        table.style.width = "100%";

        table.style.borderCollapse = "collapse";

        const header = table.insertRow();

        const columns = [
            "Experiment",
            "Model",
            "Precision",
            "Recall",
            "F1-score",
            "Accuracy",
            "Time (s)"
        ];

        for (const label of columns) {

            const cell = document.createElement("th");

            cell.textContent = label;
            cell.style.padding = "12px";

            header.appendChild(cell);
        }

        for (const result of experimentalResults) {

            const row = table.insertRow();

            const values = [
                result.experiment_name,
                result.model_name,
                formatMetric(result.precision_score),
                formatMetric(result.recall_score),
                formatMetric(result.f1_score),
                formatMetric(result.accuracy),
                formatMetric(result.execution_time)
            ];

            for (const value of values) {

                const cell = row.insertCell();

                cell.textContent = value;

                cell.style.padding = "12px";

                cell.style.borderBottom =
                    "1px solid #38384d";
            }
        }

        container.appendChild(table);

        renderPerformance();

    } catch (error) {

        el("results").textContent = error.message;
    }
}


function renderPerformance() {

    const container = el("performance");

    container.replaceChildren();

    const groups = {};

    for (const result of experimentalResults) {

        if (result.f1_score === null) continue;

        const name = result.experiment_name;

        if (!groups[name]) groups[name] = [];

        groups[name].push(result);
    }

    for (const [experiment, results] of
        Object.entries(groups)) {

        addText(container, "h3", experiment);

        for (const result of results) {

            const score = Number(result.f1_score);

            addText(
                container,
                "p",
                result.model_name +
                " — F1: " + score.toFixed(4)
            );

            const track = document.createElement("div");

            track.style.cssText =
                "height:18px;background:#28283b;" +
                "border-radius:8px;margin-bottom:20px;";

            const bar = document.createElement("div");

            bar.style.width =
                Math.max(0, Math.min(100, score * 100))
                + "%";

            bar.style.height = "100%";

            bar.style.background =
                result.model_name.includes("Hybrid")
                    ? "#10b981"
                    : "#8b5cf6";

            bar.style.borderRadius = "8px";

            track.appendChild(bar);

            container.appendChild(track);
        }
    }
}


function exportResults() {

    if (!experimentalResults.length) {

        alert("No experimental results available.");

        return;
    }

    const columns = [
        "experiment_name",
        "model_name",
        "precision_score",
        "recall_score",
        "f1_score",
        "accuracy",
        "execution_time"
    ];

    const escapeCSV = value => {

        let text = String(value ?? "");

        if (/^[=+\-@]/.test(text)) {
            text = "'" + text;
        }

        return '"' + text.replaceAll('"', '""') + '"';
    };

    const rows = [columns.join(",")];

    for (const result of experimentalResults) {

        rows.push(
            columns.map(
                key => escapeCSV(result[key])
            ).join(",")
        );
    }

    const blob = new Blob(
        [rows.join("\n")],
        {type: "text/csv;charset=utf-8;"}
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "skillbridge_research_results.csv";

    document.body.appendChild(link);

    link.click();

    link.remove();

    URL.revokeObjectURL(url);
}


async function initialize() {

    if (!token) {

        location.href = "/app";

        return;
    }

    try {

        await loadOverview();
        await loadExperiments();
        await loadResults();

    } catch (error) {

        alert(error.message);
    }
}

initialize();
