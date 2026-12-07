
const el = id => document.getElementById(id);

const token = sessionStorage.getItem("token");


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


function addText(parent, tag, text, className = "") {

    const node = document.createElement(tag);

    node.textContent = text;
    node.className = className;

    parent.appendChild(node);

    return node;
}


function addBar(parent, label, value, color) {

    addText(
        parent,
        "p",
        label + " — " + value + "%"
    );

    const background =
        document.createElement("div");

    background.style.cssText =
        "height:13px;background:#28283b;" +
        "border-radius:8px;margin-bottom:20px;";

    const bar = document.createElement("div");

    bar.style.width =
        Math.min(100, Math.max(0, value)) + "%";

    bar.style.height = "100%";
    bar.style.background = color;
    bar.style.borderRadius = "8px";

    background.appendChild(bar);
    parent.appendChild(background);
}


async function loadOverview() {

    const data = await api(
        "/api/employer/overview"
    );

    el("jobCount").textContent =
        data.total_job_advertisements.toLocaleString();

    el("titleCount").textContent =
        data.unique_job_titles.toLocaleString();

    el("occupationCount").textContent =
        data.total_occupations.toLocaleString();

    el("technologyCount").textContent =
        data.tracked_technologies;
}


async function loadSkillDemand(query) {

    const data = await api(
        "/api/employer/skill-demand?query=" +
        encodeURIComponent(query)
    );

    const container = el("skillDemand");

    container.replaceChildren();

    addText(
        container,
        "p",
        "Advertisements analyzed: " +
        data.total_jobs_analyzed
    );

    for (const skill of data.skills.slice(0, 20)) {

        addBar(
            container,
            skill.skill +
            " (" + skill.advertisements + " ads)",
            skill.demand_percentage,
            "#8b5cf6"
        );
    }
}


async function loadGapAnalysis(query) {

    const data = await api(
        "/api/employer/academic-industry-gap?query=" +
        encodeURIComponent(query)
    );

    const container = el("gapResults");

    container.replaceChildren();

    addBar(
        container,
        "Demand-weighted academic coverage",
        data.academic_coverage,
        "#10b981"
    );

    addText(
        container,
        "h2",
        "Academic Coverage",
        "success"
    );

    for (const skill of data.covered_skills) {

        addText(
            container,
            "h3",
            skill.skill
        );

        addText(
            container,
            "p",
            "Industry demand: " +
            skill.demand_percentage + "%"
        );

        const courses = skill.supporting_courses
            .map(course => course.course_code)
            .join(", ");

        addText(
            container,
            "p",
            "Supporting courses: " + courses
        );
    }

    addText(
        container,
        "h2",
        "Potential Curriculum Gaps",
        "warning"
    );

    for (const skill of data.potential_gaps) {

        addBar(
            container,
            skill.skill,
            skill.demand_percentage,
            "#f59e0b"
        );
    }

    addText(
        container,
        "p",
        "Results use historical advertisements, " +
        "a limited technical vocabulary and " +
        "provisional university course mappings."
    );
}


async function loadJobs(query) {

    const jobs = await api(
        "/api/employer/jobs?limit=20&query=" +
        encodeURIComponent(query)
    );

    const container = el("jobResults");

    container.replaceChildren();

    for (const job of jobs) {

        const card = document.createElement("div");

        card.className = "card";

        addText(
            card,
            "h3",
            job.job_title || "Untitled position"
        );

        addText(
            card,
            "p",
            "Required skills: " +
            (job.required_skills || "Not specified")
        );

        const details =
            document.createElement("details");

        addText(
            details,
            "summary",
            "View job advertisement"
        );

        addText(
            details,
            "p",
            job.job_advertisement || ""
        );

        card.appendChild(details);
        container.appendChild(card);
    }

    if (!jobs.length) {
        addText(
            container,
            "p",
            "No matching advertisements."
        );
    }
}


async function runAnalysis() {

    const query = el("jobSearch").value;

    el("status").textContent =
        "Analyzing employer requirements...";

    try {

        await Promise.all([
            loadSkillDemand(query),
            loadGapAnalysis(query),
            loadJobs(query)
        ]);

        el("status").textContent =
            "Industry analysis complete.";

    } catch (error) {

        el("status").textContent =
            error.message;
    }
}


async function initialize() {

    if (!token) {
        location.href = "/app";
        return;
    }

    try {

        await loadOverview();
        await runAnalysis();

    } catch (error) {

        el("status").textContent =
            error.message;
    }
}

initialize();
