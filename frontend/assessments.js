
const el = id => document.getElementById(id);

const token = sessionStorage.getItem("token");

let activeQuiz = null;


async function api(path, options = {}) {

    const response = await fetch(path, {
        ...options,
        headers: {
            Authorization: "Bearer " + token,
            "Content-Type": "application/json"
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
            typeof data.detail === "string"
                ? data.detail
                : "Request failed."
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


async function loadSkills() {

    const skills = await api(
        "/api/assessments/skills"
    );

    el("skill").replaceChildren();

    for (const item of skills) {

        const option = document.createElement("option");

        option.value = item.skill;

        option.textContent =
            item.skill + " — " +
            item.questions + " questions";

        el("skill").appendChild(option);
    }
}


async function startQuiz() {

    try {

        activeQuiz = await api(
            "/api/assessments/quiz?skill=" +
            encodeURIComponent(el("skill").value)
        );

        const container = el("quiz");

        container.replaceChildren();
        el("results").replaceChildren();

        addText(
            container,
            "h2",
            activeQuiz.skill + " Assessment"
        );

        for (const item of activeQuiz.questions) {

            const card = document.createElement("div");

            card.className = "card";

            addText(
                card,
                "h3",
                (item.question_id + 1) +
                ". " + item.question
            );

            item.options.forEach((option, index) => {

                const label =
                    document.createElement("label");

                label.className = "course-option";

                const radio =
                    document.createElement("input");

                radio.type = "radio";
                radio.name = "q" + item.question_id;
                radio.value = index;

                radio.style.width = "auto";
                radio.style.display = "inline-block";

                label.append(radio, " " + option);
                card.appendChild(label);
            });

            container.appendChild(card);
        }

        const submit = document.createElement("button");

        submit.textContent = "Submit Assessment";
        submit.className = "primary";
        submit.onclick = submitQuiz;

        container.appendChild(submit);

    } catch (error) {

        alert(error.message);
    }
}


async function submitQuiz() {

    if (!activeQuiz) return;

    const answers = [];

    for (const question of activeQuiz.questions) {

        const selected = document.querySelector(
            'input[name="q' +
            question.question_id +
            '"]:checked'
        );

        if (!selected) {

            alert("Please answer every question.");
            return;
        }

        answers.push(Number(selected.value));
    }

    try {

        const data = await api(
            "/api/assessments/submit",
            {
                method: "POST",
                body: JSON.stringify({
                    skill: activeQuiz.skill,
                    answers: answers
                })
            }
        );

        activeQuiz = null;

        el("quiz").replaceChildren();

        const container = el("results");

        container.replaceChildren();

        const card = document.createElement("div");

        card.className = "card";

        addText(card, "h2", "Assessment Results");

        addText(
            card,
            "h1",
            data.score + "%",
            data.score >= 80 ? "success" : "warning"
        );

        addText(
            card,
            "p",
            data.correct_answers + " out of " +
            data.total_questions + " correct"
        );

        for (const item of data.feedback) {

            addText(
                card,
                "h3",
                item.question
            );

            addText(
                card,
                "p",
                item.correct
                    ? "Correct"
                    : "Correct answer: " +
                      item.correct_answer,
                item.correct ? "success" : "error"
            );
        }

        container.appendChild(card);

        await loadHistory();

    } catch (error) {

        alert(error.message);
    }
}


async function loadHistory() {

    const history = await api(
        "/api/assessments/history"
    );

    const container = el("history");

    container.replaceChildren();

    if (!history.length) {

        addText(container, "p",
            "No assessments completed yet.");

        return;
    }

    for (const attempt of history) {

        const card = document.createElement("div");

        card.className = "card";

        addText(card, "h3", attempt.skill_name);

        addText(
            card,
            "p",
            "Score: " + attempt.score + "%"
        );

        addText(
            card,
            "p",
            attempt.created_at
        );

        container.appendChild(card);
    }
}


async function initialize() {

    if (!token) {

        location.href = "/app";
        return;
    }

    try {

        await loadSkills();
        await loadHistory();

    } catch (error) {

        alert(error.message);
    }
}

initialize();
