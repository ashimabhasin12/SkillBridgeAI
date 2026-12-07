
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
        label + ": " + value + "%"
    );

    const background = document.createElement("div");

    background.style.cssText =
        "height:14px;background:#28283b;" +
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
        "/api/university/overview"
    );

    el("courseCount").textContent =
        data.total_courses;

    el("jobCount").textContent =
        data.total_job_advertisements.toLocaleString();

    el("skillCount").textContent =
        data.total_esco_skills.toLocaleString();

    const container = el("courseList");

    container.replaceChildren();

    for (const course of data.courses) {

        const card = document.createElement("div");
        card.className = "card";

        addText(
            card,
            "h3",
            course.course_code + " — " +
            course.course_name
        );

        addText(
            card,
            "p",
            course.description || ""
        );

        addText(
            card,
            "p",
            "Competencies: " +
            (course.competencies || "")
        );

        container.appendChild(card);
    }
}


async function searchCareers() {

    const query = el("careerSearch").value;

    const occupations = await api(
        "/api/occupations?query=" +
        encodeURIComponent(query)
    );

    el("occupation").replaceChildren();

    for (const occupation of occupations) {

        const option = document.createElement("option");

        option.value = occupation.conceptUri;

        option.textContent =
            occupation.preferredLabel;

        el("occupation").appendChild(option);
    }
}


async function analyzeCurriculum() {

    const uri = el("occupation").value;

    if (!uri) {
        alert("Select an occupation.");
        return;
    }

    el("results").textContent =
        "Analyzing curriculum...";

    try {

        const data = await api(
            "/api/university/curriculum-analysis" +
            "?occupation_uri=" +
            encodeURIComponent(uri)
        );

        const container = el("results");

        container.replaceChildren();

        const summary = document.createElement("div");
        summary.className = "card";

        addText(
            summary,
            "h2",
            data.occupation
        );

        addBar(
            summary,
            "Overall curriculum coverage",
            data.curriculum_coverage,
            "#8b5cf6"
        );

        addBar(
            summary,
            "Essential competency coverage",
            data.essential_coverage,
            "#10b981"
        );

        addText(
            summary,
            "p",
            "Required competencies: " +
            data.total_required_skills
        );

        addText(
            summary,
            "p",
            "Mapped competencies: " +
            data.covered_count
        );

        addText(
            summary,
            "p",
            "Unmapped competencies: " +
            data.uncovered_count
        );

        addText(
            summary,
            "p",
            "Coverage is based on provisional course mappings."
        );

        container.appendChild(summary);

        const covered = document.createElement("div");

        covered.className = "card";

        addText(
            covered,
            "h2",
            "Competencies Covered",
            "success"
        );

        for (const skill of data.covered_skills) {

            addText(covered, "h3", skill.skill);

            const courses = skill.supporting_courses
                .map(course => course.course_code)
                .join(", ");

            addText(
                covered,
                "p",
                "Supporting courses: " + courses
            );
        }

        container.appendChild(covered);

        const gaps = document.createElement("div");
        gaps.className = "card";

        addText(
            gaps,
            "h2",
            "Potential Curriculum Gaps",
            "warning"
        );

        for (const skill of data.uncovered_skills) {

            addText(gaps, "h3", skill.skill);

            addText(
                gaps,
                "p",
                "Industry importance: " +
                skill.importance
            );

            addText(
                gaps,
                "p",
                "Recommendation: Review existing course " +
                "learning outcomes for this competency."
            );
        }

        container.appendChild(gaps);

    } catch (error) {

        el("results").textContent = error.message;
    }
}


async function loadJobDemand() {

    const jobs = await api(
        "/api/university/job-demand"
    );

    const container = el("jobDemand");

    container.replaceChildren();

    const max = Math.max(
        1,
        ...jobs.map(job => job.advertisements)
    );

    for (const job of jobs) {

        addText(
            container,
            "p",
            job.job_title + " — " +
            job.advertisements + " advertisements"
        );

        const bar = document.createElement("div");

        bar.style.cssText =
            "height:12px;background:#8b5cf6;" +
            "border-radius:6px;margin-bottom:15px;";

        bar.style.width =
            (job.advertisements / max * 100) + "%";

        container.appendChild(bar);
    }
}


async function initialize() {

    if (!token) {
        location.href = "/app";
        return;
    }

    try {

        await loadOverview();
        await searchCareers();
        await loadJobDemand();

    } catch (error) {

        alert(error.message);
    }
}

initialize();
