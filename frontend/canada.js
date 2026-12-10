
const API = "/api/canada";

const $ = (id) => document.getElementById(id);

function formatNumber(value) {
    return value == null
        ? "N/A"
        : Number(value).toLocaleString("en-CA");
}

function formatSalary(value) {
    return value == null
        ? "N/A"
        : Number(value).toLocaleString("en-CA", {
            style: "currency",
            currency: "CAD",
            maximumFractionDigits: 0
        });
}

async function fetchData(url, options = {}) {

    const response = await fetch(url, options);

    if (!response.ok) {
        throw new Error(`Request failed: ${response.status}`);
    }

    return await response.json();
}

async function loadStatistics() {

    try {

        const data = await fetchData(
            `${API}/statistics`
        );

        $("totalRecords").textContent =
            formatNumber(data.total_records);

        $("uniqueCompetencies").textContent =
            formatNumber(data.unique_competencies);

        $("categoryCount").textContent =
            Object.keys(data.categories).length;

        $("reportingDays").textContent =
            `${data.reporting_days} days`;

    } catch (error) {

        $("filterNotice").textContent =
            "Unable to load Canadian dataset statistics.";

        console.error(error);
    }
}

async function loadSkills() {

    const category = $("categoryFilter").value;
    const button = $("loadSkills");

    button.disabled = true;
    button.textContent = "Loading...";

    try {

        const data = await fetchData(
            `${API}/skills?category=${
                encodeURIComponent(category)
            }&limit=20`
        );

        renderTable(data.skills);
        renderChart(data.skills.slice(0, 10));

    } catch (error) {

        $("demandChart").textContent =
            "Unable to retrieve competency data.";

        $("skillsTable").replaceChildren();

        console.error(error);

    } finally {

        button.disabled = false;
        button.textContent = "View Competencies";
    }
}

function renderTable(skills) {

    const table = $("skillsTable");

    table.replaceChildren();

    for (const skill of skills) {

        const row = document.createElement("tr");

        const values = [
            skill.competency,
            skill.category,
            formatNumber(skill.job_postings),
            formatSalary(skill.median_salary)
        ];

        for (const value of values) {

            const cell = document.createElement("td");

            cell.textContent = value;

            row.appendChild(cell);
        }

        table.appendChild(row);
    }
}

function renderChart(skills) {

    const chart = $("demandChart");

    chart.replaceChildren();

    const max = Math.max(
        1,
        ...skills.map(s => Number(s.job_postings) || 0)
    );

    for (const skill of skills) {

        const row = document.createElement("div");
        row.className = "chart-row";

        const label = document.createElement("div");
        label.className = "chart-label";

        const name = document.createElement("span");
        name.textContent = skill.competency;

        const count = document.createElement("span");
        count.textContent =
            formatNumber(skill.job_postings);

        label.append(name, count);

        const track = document.createElement("div");
        track.className = "chart-track";

        const bar = document.createElement("div");
        bar.className = "chart-bar";

        bar.style.width =
            `${Number(skill.job_postings) / max * 100}%`;

        track.appendChild(bar);

        row.append(label, track);

        chart.appendChild(row);
    }
}

async function analyzeSkills() {

    const skills = $("studentSkills").value
        .split(/[,;\n]+/)
        .map(skill => skill.trim())
        .filter(Boolean);

    if (!skills.length) {

        $("analysisStatus").textContent =
            "Please enter at least one competency.";

        $("analysisResults").hidden = true;

        return;
    }

    const button = $("analyzeSkills");

    button.disabled = true;
    button.textContent = "Analyzing...";

    $("analysisResults").hidden = true;

    $("analysisStatus").textContent =
        "Comparing your skills with employer evidence...";

    try {

        const report = await fetchData(
            `${API}/analyze`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ skills })
            }
        );

        $("matchedCount").textContent =
            report.matched_count;

        $("gapCount").textContent =
            report.potential_gap_count;

        $("coverageScore").textContent =
            `${report.competency_coverage}%`;

        $("weightedScore").textContent =
            report.demand_weighted_coverage == null
                ? "Pending"
                : `${report.demand_weighted_coverage}%`;

        renderSkillList(
            "matchedSkills",
            report.matched_skills
        );

        renderSkillList(
            "missingSkills",
            report.potential_gaps
        );

        $("analysisResults").hidden = false;

        $("analysisStatus").textContent =
            "Competency comparison completed.";

    } catch (error) {

        $("analysisStatus").textContent =
            "Analysis failed. Check the backend server.";

        console.error(error);

    } finally {

        button.disabled = false;

        button.textContent =
            "Analyze My Competencies";
    }
}

function renderSkillList(id, skills) {

    const container = $(id);

    container.replaceChildren();

    if (!skills.length) {

        container.textContent =
            "No competencies in this category.";

        return;
    }

    for (const skill of skills) {

        const item = document.createElement("div");

        item.className = "skill-item";

        const name = document.createElement("strong");

        name.textContent = skill.competency;

        const category = document.createElement("div");

        category.className = "muted";

        category.textContent =
            skill.categories.join(", ");

        item.append(name, category);

        container.appendChild(item);
    }
}

document.addEventListener("DOMContentLoaded", () => {

    $("loadSkills").addEventListener(
        "click", loadSkills
    );

    $("categoryFilter").addEventListener(
        "change", loadSkills
    );

    $("analyzeSkills").addEventListener(
        "click", analyzeSkills
    );

    loadStatistics();
    loadSkills();
});
