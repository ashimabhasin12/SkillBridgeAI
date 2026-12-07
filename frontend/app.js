
let token = sessionStorage.getItem("token");
let authMode = "login";

const el = id => document.getElementById(id);

async function api(path, options = {}) {
    const headers = new Headers(options.headers || {});

    if (token) {
        headers.set("Authorization", "Bearer " + token);
    }

    if (!(options.body instanceof FormData)) {
        headers.set("Content-Type", "application/json");
    }

    const response = await fetch(path, {
        ...options,
        headers
    });

    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : "Request failed."
        );
    }

    return data;
}

async function loadStatistics() {
    try {
        const data = await api("/api/statistics");

        el("skillCount").textContent =
            data.esco_skills.toLocaleString();

        el("jobCount").textContent =
            data.employer_jobs.toLocaleString();

        el("occupationCount").textContent =
            data.esco_occupations.toLocaleString();

        el("courseCount").textContent =
            data.university_courses;

    } catch (error) {
        console.error(error);
    }
}

function showLanding() {
    el("landing").classList.remove("hidden");
    el("authSection").classList.add("hidden");
    el("dashboard").classList.add("hidden");
}

function showAuth(mode) {
    authMode = mode;

    el("landing").classList.add("hidden");
    el("dashboard").classList.add("hidden");
    el("authSection").classList.remove("hidden");

    el("authTitle").textContent =
        mode === "login" ? "Welcome Back" : "Create Account";

    el("authButton").textContent =
        mode === "login" ? "Login" : "Register";

    el("fullName").classList.toggle(
        "hidden", mode === "login"
    );

    el("fullName").required = mode === "register";
    el("authMessage").textContent = "";
}

el("authForm").addEventListener("submit", async event => {
    event.preventDefault();

    const payload = {
        email: el("email").value,
        password: el("password").value
    };

    if (authMode === "register") {
        payload.full_name = el("fullName").value;
    }

    try {
        const data = await api(
            "/api/auth/" + authMode,
            {
                method: "POST",
                body: JSON.stringify(payload)
            }
        );

        token = data.access_token;
        sessionStorage.setItem("token", token);

        el("password").value = "";

        await showDashboard();

    } catch (error) {
        el("authMessage").textContent = error.message;
        el("authMessage").className = "error";
    }
});

async function showDashboard() {
    const user = await api("/api/auth/me");

    el("landing").classList.add("hidden");
    el("authSection").classList.add("hidden");
    el("dashboard").classList.remove("hidden");

    el("welcome").textContent =
        "Welcome, " + user.full_name;

    await loadCourses();
    await searchCareers();
}

async function loadCourses() {
    const courses = await api("/api/courses");
    el("courses").replaceChildren();

    for (const course of courses) {
        const label = document.createElement("label");
        label.className = "course-option";

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.value = course.course_code;

        label.append(
            checkbox,
            course.course_code + " — " + course.course_name
        );

        el("courses").appendChild(label);
    }
}

async function searchCareers() {
    try {
        const query = el("careerSearch").value || "developer";

        const occupations = await api(
            "/api/occupations?query=" +
            encodeURIComponent(query)
        );

        el("occupation").replaceChildren();

        for (const occupation of occupations) {
            const option = document.createElement("option");

            option.value = occupation.conceptUri;
            option.textContent = occupation.preferredLabel;

            el("occupation").appendChild(option);
        }

        if (!occupations.length) {
            alert("No matching careers found.");
        }

    } catch (error) {
        alert(error.message);
    }
}

async function uploadResume() {
    const file = el("resumeFile").files[0];

    if (!file) {
        alert("Please select a resume.");
        return;
    }

    const form = new FormData();
    form.append("file", file);

    try {
        const data = await api("/api/upload-resume", {
            method: "POST",
            body: form
        });

        el("resumeText").value = data.extracted_text;

    } catch (error) {
        alert(error.message);
    }
}

function addText(parent, tag, text, className = "") {
    const node = document.createElement(tag);

    node.textContent = text;
    node.className = className;

    parent.appendChild(node);

    return node;
}

async function analyzeProfile() {
    const codes = [
        ...document.querySelectorAll("#courses input:checked")
    ].map(input => input.value);

    if (!el("occupation").value) {
        alert("Select a target career.");
        return;
    }

    const payload = {
        resume_text: el("resumeText").value,
        occupation_uri: el("occupation").value,
        course_codes: codes,
        weekly_hours: Number(el("weeklyHours").value)
    };

    el("analysisResults").textContent =
        "Analyzing competencies...";

    try {
        const data = await api("/api/analyze", {
            method: "POST",
            body: JSON.stringify(payload)
        });

        renderResults(data);

    } catch (error) {
        el("analysisResults").textContent = error.message;
    }
}

function renderResults(data) {
    const report = data.report;
    const container = el("analysisResults");

    container.replaceChildren();

    const summary = document.createElement("div");
    summary.className = "card";

    addText(summary, "h2", "Skill Gap Analysis");

    addText(summary, "h3", report.occupation_name);

    addText(summary, "p",
        "Resume coverage: " +
        report.resume_match_score + "%");

    addText(summary, "p",
        "Combined academic and resume coverage: " +
        report.combined_coverage_score + "%");

    addText(summary, "p",
        "These scores measure matching evidence, not verified ability.");

    container.appendChild(summary);

    const groups = [
        ["Matched Skills", report.matched_skills, "success"],
        ["Academic Knowledge", report.academic_only_skills, "warning"],
        ["Missing Skill Evidence", report.missing_skills, "error"]
    ];

    for (const [title, skills, color] of groups) {
        const card = document.createElement("div");
        card.className = "card";

        addText(card, "h2",
            title + " (" + skills.length + ")", color);

        for (const item of skills) {
            addText(card, "p",
                item.skill + " — " + item.importance);
        }

        container.appendChild(card);
    }

    const roadmap = document.createElement("div");
    roadmap.className = "card";

    addText(roadmap, "h2", "Personalized Learning Roadmap");

    addText(roadmap, "p",
        "Estimated duration: " +
        data.total_learning_weeks + " weeks");

    for (const [week, items] of Object.entries(data.roadmap)) {
        addText(roadmap, "h3", week);

        for (const item of items) {
            addText(roadmap, "h4",
                item.skill + " — " +
                item.scheduled_hours + " hours");

            addText(roadmap, "p", item.practical_task);
            addText(roadmap, "p", "Priority: " + item.priority);

            const link = addText(
                roadmap, "a", "Learning resource"
            );

            link.href = item.resource_url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
        }
    }

    container.appendChild(roadmap);
}

function logout() {
    token = null;
    sessionStorage.removeItem("token");

    el("resumeText").value = "";
    el("resumeFile").value = "";
    el("analysisResults").replaceChildren();

    showLanding();
}

loadStatistics();

if (token) {
    showDashboard().catch(logout);
}


let currentReport = null;

const originalRenderResults = renderResults;

renderResults = function(data) {

    currentReport = data;

    originalRenderResults(data);

    const actions = document.createElement("div");
    actions.className = "card";

    const saveButton = document.createElement("button");
    saveButton.textContent = "Save Analysis Report";
    saveButton.className = "primary";
    saveButton.onclick = saveCurrentReport;

    const historyButton = document.createElement("button");
    historyButton.textContent = "View Report History";
    historyButton.onclick = loadReportHistory;

    actions.append(saveButton, historyButton);

    el("analysisResults").prepend(actions);
};


async function saveCurrentReport() {

    if (!currentReport || !token) {
        alert("Login and complete an analysis first.");
        return;
    }

    try {

        const data = await api("/api/reports/save", {
            method: "POST",
            body: JSON.stringify(currentReport)
        });

        alert(data.message);

    } catch (error) {

        alert(error.message);
    }
}


async function loadReportHistory() {

    if (!token) return;

    try {

        const reports = await api("/api/reports/history");

        const container = el("analysisResults");
        container.replaceChildren();

        addText(container, "h2", "My Analysis History");

        if (!reports.length) {

            addText(container, "p", "No saved reports yet.");
            return;
        }

        for (const report of reports) {

            const card = document.createElement("div");
            card.className = "card";

            addText(card, "h3", report.occupation_name);

            addText(
                card,
                "p",
                "Resume coverage: " +
                report.resume_score + "%"
            );

            addText(
                card,
                "p",
                "Combined coverage: " +
                report.combined_score + "%"
            );

            addText(card, "p", report.created_at);

            const view = document.createElement("button");
            view.textContent = "View Report";

            view.onclick = async () => {
                try {
                    const data = await api(
                        "/api/reports/" + report.report_id
                    );
                    renderResults(data);
                } catch (error) {
                    alert(error.message);
                }
            };

            const remove = document.createElement("button");
            remove.textContent = "Delete Report";

            remove.onclick = async () => {

                if (!confirm("Delete this report?")) return;

                try {
                    await api(
                        "/api/reports/" + report.report_id,
                        {method: "DELETE"}
                    );

                    loadReportHistory();

                } catch (error) {
                    alert(error.message);
                }
            };

            card.append(view, remove);
            container.appendChild(card);
        }

    } catch (error) {

        alert(error.message);
    }
}

const historyNav = document.createElement("button");
historyNav.textContent = "Report History";
historyNav.onclick = loadReportHistory;

document.querySelector(".sidebar").appendChild(historyNav);

const originalLogout = logout;

logout = function() {
    currentReport = null;
    originalLogout();
};

const universityNav = document.createElement("button");

universityNav.textContent = "University Analytics";

universityNav.onclick = function() {
    location.href = "/university";
};

document.querySelector(".sidebar")
    .appendChild(universityNav);

const employerNav = document.createElement("button");

employerNav.textContent = "Industry Analytics";

employerNav.onclick = function() {
    location.href = "/employer";
};

document.querySelector(".sidebar")
    .appendChild(employerNav);


analyzeProfile = async function() {

    const codes = [
        ...document.querySelectorAll(
            "#courses input:checked"
        )
    ].map(input => input.value);

    if (!token) {
        alert("Please login first.");
        return;
    }

    if (!el("occupation").value) {
        alert("Select a target career.");
        return;
    }

    const payload = {
        resume_text: el("resumeText").value,
        occupation_uri: el("occupation").value,
        course_codes: codes,
        weekly_hours: Number(
            el("weeklyHours").value
        ),
        method: el("analysisMethod").value
    };

    el("analysisResults").textContent =
        "Performing competency analysis...";

    try {

        const data = await api(
            "/api/hybrid/analyze",
            {
                method: "POST",
                body: JSON.stringify(payload)
            }
        );

        renderResults(data);

        const methodInfo =
            document.createElement("div");

        methodInfo.className = "card";

        addText(
            methodInfo,
            "h3",
            "AI Analysis Method"
        );

        addText(
            methodInfo,
            "p",
            data.report.analysis_method
        );

        el("analysisResults")
            .prepend(methodInfo);

    } catch (error) {

        el("analysisResults").textContent =
            error.message;
    }
};

const assessmentNav = document.createElement("button");

assessmentNav.textContent = "Competency Assessments";

assessmentNav.onclick = function() {
    location.href = "/assessments";
};

document.querySelector(".sidebar")
    .appendChild(assessmentNav);

const researchNav = document.createElement("button");

researchNav.textContent = "Research Laboratory";

researchNav.onclick = function() {
    location.href = "/research";
};

document.querySelector(".sidebar")
    .appendChild(researchNav);

function addAssistantNavigation() {

    if (document.getElementById("aiAssistantLink")) {
        return;
    }

    const link = document.createElement("a");

    link.id = "aiAssistantLink";

    link.href = "/assistant";

    link.textContent = "AI Career Assistant";

    link.style.cssText = `
        position: fixed;
        bottom: 25px;
        right: 25px;
        background: #7c3aed;
        color: white;
        padding: 15px 22px;
        border-radius: 12px;
        text-decoration: none;
        z-index: 1000;
        font-weight: bold;
    `;

    if (
        sessionStorage.getItem("token") ||
        sessionStorage.getItem("access_token")
    ) {
        document.body.appendChild(link);
    }

}

setInterval(() => {

    const loggedIn =
        sessionStorage.getItem("token") ||
        sessionStorage.getItem("access_token");

    if (loggedIn) {

        addAssistantNavigation();

    } else {

        document.getElementById(
            "aiAssistantLink"
        )?.remove();

    }

}, 1000);