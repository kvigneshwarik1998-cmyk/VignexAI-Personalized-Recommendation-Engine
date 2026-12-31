const API_URL = "https://vignexai-personalized-recommendation-1qes.onrender.com";

// =========================================
// COMMON HELPERS
// =========================================

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, function (character) {
        const characters = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return characters[character];
    });
}

function formatMetric(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(4) : "N/A";
}

function getInputValue(id) {
    return document.getElementById(id).value.trim();
}

function setResult(id, message) {
    document.getElementById(id).innerHTML = message;
}

function setButtonLoading(button, loading, loadingText, originalText) {
    button.disabled = loading;
    button.textContent = loading ? loadingText : originalText;
}


// =========================================
// GET RECOMMENDATIONS
// =========================================

async function getRecommendations() {
    const userId = getInputValue("userId");
    const method = document.getElementById("method").value;
    const results = document.getElementById("results");
    const button = document.getElementById("recommendBtn");

    if (!userId || !Number.isInteger(Number(userId)) || Number(userId) < 1) {
        results.innerHTML = "<p>Please enter a valid User ID.</p>";
        return;
    }

    results.innerHTML = "<p>Loading recommendations...</p>";

    setButtonLoading(button, true, "Loading...", "✦ Get Recommendations");

    try {
        const response = await fetch(
            `${API_URL}/${method}/${encodeURIComponent(userId)}`
        );

        if (!response.ok) {
            throw new Error("Recommendation API error: " + response.status);
        }

        const data = await response.json();

        if (!data.recommendations || data.recommendations.length === 0) {
            results.innerHTML = "<p>No recommendations found.</p>";
            return;
        }

        let html = "<h3>✦ Recommended Courses</h3>";

        data.recommendations.forEach((item, index) => {
            const name = escapeHTML(item.item_name || "Course");
            const category = escapeHTML(item.category || "General");
            const score = Number(item.score);

            html += `
                <div class="recommendation-card">
                    <h4>${index + 1}. ${name}</h4>
                    <p>Category: ${category}</p>
                    <p>Score: ${Number.isFinite(score) ? score.toFixed(4) : "N/A"}</p>
                </div>
            `;
        });

        results.innerHTML = html;

    } catch (error) {
        results.innerHTML =
            "<p>Error: " + escapeHTML(error.message) + "</p>";
    } finally {
        setButtonLoading(button, false, "Loading...", "✦ Get Recommendations");
    }
}


// =========================================
// EVALUATE MODEL
// =========================================

async function evaluateModel() {
    const userId = getInputValue("userId");
    const results = document.getElementById("evaluationResults");
    const button = document.getElementById("evaluateBtn");

    if (!userId || !Number.isInteger(Number(userId)) || Number(userId) < 1) {
        results.innerHTML = "<p>Please enter a valid User ID.</p>";
        return;
    }

    results.innerHTML = "<p>Evaluating model...</p>";

    setButtonLoading(button, true, "Evaluating...", "Evaluate Model ↗");

    try {
        const response = await fetch(
            `${API_URL}/evaluate/${encodeURIComponent(userId)}`
        );

        if (!response.ok) {
            throw new Error("Evaluation API error: " + response.status);
        }

        const data = await response.json();
        const evaluation = data.evaluation;

        if (!evaluation) {
            throw new Error("Evaluation data not found.");
        }

        const precision = Number(evaluation.precision);
        const recall = Number(evaluation.recall);
        const f1 = Number(evaluation.f1_score);

        results.innerHTML = `
            <h3>Evaluation Results</h3>

            <div class="metric-placeholder">
                <span>01</span>
                <div>
                    <strong>Precision</strong>
                    <small>Recommendation relevance</small>
                </div>
                <b>${formatMetric(precision)}</b>
            </div>

            <div class="metric-placeholder">
                <span>02</span>
                <div>
                    <strong>Recall</strong>
                    <small>Relevant items identified</small>
                </div>
                <b>${formatMetric(recall)}</b>
            </div>

            <div class="metric-placeholder">
                <span>03</span>
                <div>
                    <strong>F1 Score</strong>
                    <small>Balance of precision and recall</small>
                </div>
                <b>${formatMetric(f1)}</b>
            </div>
        `;

    } catch (error) {
        results.innerHTML =
            "<p>Error: " + escapeHTML(error.message) + "</p>";
    } finally {
        setButtonLoading(button, false, "Evaluating...", "Evaluate Model ↗");
    }
}


// =========================================
// REDIS, DATABASE AND MLFLOW STATUS
// =========================================

async function checkService(endpoint, elementId, successMessage) {
    const element = document.getElementById(elementId);

    try {
        const response = await fetch(`${API_URL}${endpoint}`);

        if (!response.ok) {
            throw new Error("Service unavailable");
        }

        const data = await response.json();

        let connected = false;

        if (elementId === "redisStatus") {
            connected = data.redis === "connected";

        } else if (elementId === "databaseStatus") {
            // PostgreSQL response uses "database", not "status"
            connected = data.database === "connected";

        } else if (elementId === "mlflowStatus") {
            connected = data.mlflow === "connected";
        }

        if (!connected) {
            throw new Error("Service not connected");
        }

        element.textContent = successMessage;
        element.className = "service-status service-online";

        return data;

    } catch (error) {
        element.textContent = "Disconnected";
        element.className = "service-status service-offline";
        return null;
    }
}


// =========================================
// REFRESH ALL SERVICE STATUSES
// =========================================

async function refreshSystemStatus() {
    const ids = ["redisStatus", "databaseStatus", "mlflowStatus"];

    ids.forEach(id => {
        const element = document.getElementById(id);
        element.textContent = "Checking...";
        element.className = "service-status";
    });

    const kafka = document.getElementById("kafkaStatus");
    kafka.textContent = "Use tracking to test";
    kafka.className = "service-status";

    await Promise.all([
        checkService("/redis-status", "redisStatus", "Connected"),
        checkService("/database-status", "databaseStatus", "Connected"),
        checkService("/mlflow-status", "mlflowStatus", "Connected")
    ]);
}


// =========================================
// KAFKA INTERACTION TRACKING
// =========================================

async function trackInteraction() {
    const userId = getInputValue("interactionUserId");
    const itemId = getInputValue("interactionItemId");
    const action = document.getElementById("interactionAction").value;

    const result = document.getElementById("interactionResult");
    const button = document.getElementById("trackInteractionBtn");

    if (
        !userId ||
        !itemId ||
        !Number.isInteger(Number(userId)) ||
        !Number.isInteger(Number(itemId)) ||
        Number(userId) < 1 ||
        Number(itemId) < 1
    ) {
        result.textContent = "Please enter valid User ID and Item ID.";
        return;
    }

    result.textContent = "Sending interaction event...";

    setButtonLoading(button, true, "Sending...", "Send Interaction Event ↗");

    try {
        const response = await fetch(
            `${API_URL}/track-interaction/${userId}/${itemId}?action=${encodeURIComponent(action)}`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {
            throw new Error("Interaction API error: " + response.status);
        }

        const data = await response.json();

        result.innerHTML = `
            <strong>Interaction submitted successfully!</strong>
            <p>User ID: ${escapeHTML(data.user_id ?? userId)}</p>
            <p>Item ID: ${escapeHTML(data.item_id ?? itemId)}</p>
            <p>Action: ${escapeHTML(data.action ?? action)}</p>
            <p>Event sent to the backend.</p>
        `;

        const kafka = document.getElementById("kafkaStatus");
        kafka.textContent = "Event submitted";
        kafka.className = "service-status service-online";

    } catch (error) {
        result.textContent = "Error: " + error.message;
    } finally {
        setButtonLoading(button, false, "Sending...", "Send Interaction Event ↗");
    }
}


// =========================================
// CONTEXTUAL BANDIT FEEDBACK
// =========================================

async function submitBanditFeedback() {
    const userId = getInputValue("feedbackUserId");
    const itemId = getInputValue("feedbackItemId");
    const reward = getInputValue("rewardValue");

    const result = document.getElementById("feedbackResult");
    const button = document.getElementById("feedbackBtn");

    if (
        !userId ||
        !itemId ||
        !Number.isInteger(Number(userId)) ||
        !Number.isInteger(Number(itemId)) ||
        Number(userId) < 1 ||
        Number(itemId) < 1
    ) {
        result.textContent = "Please enter valid User ID and Item ID.";
        return;
    }

    if (
        reward === "" ||
        !Number.isFinite(Number(reward)) ||
        Number(reward) < -1 ||
        Number(reward) > 1
    ) {
        result.textContent = "Reward must be between -1 and 1.";
        return;
    }

    result.textContent = "Submitting bandit feedback...";

    setButtonLoading(button, true, "Submitting...", "Submit Bandit Feedback ↗");

    try {
        const response = await fetch(
            `${API_URL}/bandit-feedback/${userId}/${itemId}?reward=${encodeURIComponent(reward)}`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {
            throw new Error("Bandit feedback API error: " + response.status);
        }

        const data = await response.json();

        result.innerHTML = `
            <strong>Bandit feedback submitted successfully!</strong>
            <p>User ID: ${escapeHTML(userId)}</p>
            <p>Item ID: ${escapeHTML(itemId)}</p>
            <p>Reward: ${escapeHTML(reward)}</p>
            <p>${escapeHTML(data.message || "Recommendation weights updated.")}</p>
        `;

    } catch (error) {
        result.textContent = "Error: " + error.message;
    } finally {
        setButtonLoading(button, false, "Submitting...", "Submit Bandit Feedback ↗");
    }
}


// =========================================
// TWO-TOWER MODEL RETRAINING
// =========================================

async function retrainTwoTower() {
    const result = document.getElementById("retrainResult");
    const button = document.getElementById("retrainBtn");

    result.textContent = "Two-Tower model retraining in progress...";

    setButtonLoading(button, true, "Retraining Model...", "↻ Retrain Two-Tower Model");

    try {
        const response = await fetch(
            `${API_URL}/retrain-two-tower`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {
            throw new Error("Model retraining API error: " + response.status);
        }

        const data = await response.json();

        result.innerHTML = `
            <strong>Two-Tower retraining completed!</strong>
            <p>${escapeHTML(data.message || "Model training request completed.")}</p>
            <p>Response: ${escapeHTML(JSON.stringify(data))}</p>
        `;

        await checkService(
            "/mlflow-status",
            "mlflowStatus",
            "Connected"
        );

    } catch (error) {
        result.textContent = "Error: " + error.message;
    } finally {
        setButtonLoading(button, false, "Retraining Model...", "↻ Retrain Two-Tower Model");
    }
}


// =========================================
// INITIALIZE DASHBOARD
// =========================================

document.addEventListener("DOMContentLoaded", function () {
    refreshSystemStatus();
});
