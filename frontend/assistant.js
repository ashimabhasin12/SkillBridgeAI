
const token =
    sessionStorage.getItem("token") ||
    sessionStorage.getItem("access_token");

const chatArea =
    document.getElementById("chatArea");

const sendButton =
    document.getElementById("sendButton");

const previewButton =
    document.getElementById("previewButton");

if (!token) {

    alert("Please log in first.");

    window.location.href = "/app";

}


async function apiRequest(path, options = {}) {

    const response = await fetch(path, {

        ...options,

        headers: {

            "Content-Type": "application/json",

            "Authorization": `Bearer ${token}`,

            ...(options.headers || {})

        }

    });

    if (response.status === 401) {

        window.location.href = "/app";

        throw new Error("Session expired.");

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


function getPayload() {

    return {

        model:
            document.getElementById("model").value,

        mode:
            document.getElementById("mode").value,

        career:
            document.getElementById("career").value.trim(),

        student_profile:
            document.getElementById("studentProfile")
                .value.trim(),

        course_codes:
            document.getElementById("courseCodes")
                .value
                .split(/[,;\n]+/)
                .map(item => item.trim())
                .filter(Boolean),

        use_rag:
            document.getElementById("useRag").checked,

        question:
            document.getElementById("question").value.trim()

    };

}


function addMessage(role, title, message, metadata = "") {

    const container =
        document.createElement("div");

    container.className =

        role === "user"
            ? "message user-message"
            : "message ai-message";

    const heading =
        document.createElement("div");

    heading.className = "message-title";

    heading.textContent = title;

    const content =
        document.createElement("div");

    content.textContent = message;

    container.appendChild(heading);

    container.appendChild(content);

    if (metadata) {

        const meta =
            document.createElement("div");

        meta.className = "message-meta";

        meta.textContent = metadata;

        container.appendChild(meta);

    }

    chatArea.appendChild(container);

    chatArea.scrollTop = chatArea.scrollHeight;

    return container;

}


async function loadModels() {

    const status =
        document.getElementById("modelStatus");

    try {

        const data = await apiRequest(
            "/api/llm/models"
        );

        const select =
            document.getElementById("model");

        let available = 0;

        for (const model of data.models) {

            const option = Array.from(
                select.options
            ).find(item => item.value === model.id);

            if (option) {

                option.disabled = !model.available;

                if (model.available) {

                    available++;

                }

            }

        }

        const firstAvailable = Array.from(
            select.options
        ).find(option => !option.disabled);

        if (firstAvailable) {

            select.value = firstAvailable.value;

        }

        status.textContent =
            `${available}/3 local models available`;

        sendButton.disabled = available === 0;

    } catch (error) {

        status.textContent = error.message;

        sendButton.disabled = true;

    }

}


function showSources(sources) {

    const panel =
        document.getElementById("sourcePanel");

    const content =
        document.getElementById("sourceContent");

    if (!sources || Object.keys(sources).length === 0) {

        panel.hidden = true;

        return;

    }

    content.textContent =
        JSON.stringify(sources, null, 2);

    panel.hidden = false;

}


async function sendMessage() {

    const payload = getPayload();

    if (!payload.question) {

        alert("Please enter a question.");

        return;

    }

    if (!payload.career) {

        alert("Please enter your target career.");

        return;

    }

    addMessage(
        "user",
        "You",
        payload.question
    );

    document.getElementById("question").value = "";

    sendButton.disabled = true;

    sendButton.textContent = "Generating...";

    const loading = addMessage(

        "ai",

        "SkillBridge AI",

        "Processing your request using the selected model..."

    );

    try {

        const data = await apiRequest(

            "/api/llm/chat",

            {

                method: "POST",

                body: JSON.stringify(payload)

            }

        );

        loading.remove();

        addMessage(

            "ai",

            data.model_name,

            data.response || "No response generated.",

            `RAG: ${data.rag_enabled ? "Enabled" : "Disabled"}`
            + ` | Time: ${data.total_execution_time}s`
            + ` | Output tokens: ${data.output_tokens}`
            + ` | Speed: ${data.tokens_per_second} tokens/sec`
            + (data.done_reason === "length"
                ? " | Output reached token limit"
                : "")

        );

        showSources(data.sources);

    } catch (error) {

        loading.remove();

        addMessage(

            "ai",

            "Request Error",

            error.message

        );

    } finally {

        sendButton.disabled = false;

        sendButton.textContent = "Generate Response";

    }

}


async function previewKnowledge() {

    const payload = getPayload();

    if (!payload.question) {

        payload.question =
            "What competencies are required for this career?";

    }

    previewButton.disabled = true;

    try {

        const data = await apiRequest(

            "/api/llm/retrieve",

            {

                method: "POST",

                body: JSON.stringify(payload)

            }

        );

        document.getElementById(
            "sourceContent"
        ).textContent = data.formatted_context;

        document.getElementById(
            "sourcePanel"
        ).hidden = false;

    } catch (error) {

        alert(error.message);

    } finally {

        previewButton.disabled = false;

    }

}


sendButton.addEventListener(
    "click",
    sendMessage
);

previewButton.addEventListener(
    "click",
    previewKnowledge
);


document.getElementById("clearButton")
    .addEventListener("click", () => {

        chatArea.replaceChildren();

        addMessage(

            "ai",

            "SkillBridge AI",

            "Conversation cleared. How can I help you?"

        );

        document.getElementById(
            "sourcePanel"
        ).hidden = true;

    });


document.querySelectorAll(".quick-actions button")
    .forEach(button => {

        button.addEventListener("click", () => {

            document.getElementById("mode").value =
                button.dataset.mode;

            document.getElementById("question").value =
                button.dataset.question;

        });

    });


document.getElementById("question")
    .addEventListener("keydown", event => {

        if (
            event.key === "Enter" &&
            event.ctrlKey &&
            !sendButton.disabled
        ) {

            event.preventDefault();

            sendMessage();

        }

    });


loadModels();
