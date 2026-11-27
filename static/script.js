// Tab Switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
});

// Quick Demo Presets
const SAFE_SAMPLE = {
    ph: 7.2,
    Hardness: 185.0,
    Solids: 14500.0,
    Chloramines: 3.4,
    Sulfate: 240.0,
    Conductivity: 360.0,
    Organic_carbon: 9.2,
    Trihalomethanes: 58.0,
    Turbidity: 3.1,
};

const UNSAFE_SAMPLE = {
    ph: 4.1,
    Hardness: 325.0,
    Solids: 41200.0,
    Chloramines: 10.8,
    Sulfate: 440.0,
    Conductivity: 680.0,
    Organic_carbon: 21.5,
    Trihalomethanes: 112.0,
    Turbidity: 6.4,
};

function fillForm(values) {
    Object.entries(values).forEach(([key, val]) => {
        const input = document.getElementById(key);
        if (input) input.value = val;
    });
}

document.getElementById("preset-safe").addEventListener("click", () => fillForm(SAFE_SAMPLE));
document.getElementById("preset-unsafe").addEventListener("click", () => fillForm(UNSAFE_SAMPLE));

let lastPayload = null;

// Staged Calculation Loader (~1.95 seconds total)
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function runCalculationSequence() {
    const steps = document.querySelectorAll("#loader-steps li");
    const bar = document.getElementById("loader-bar-fill");
    const statusText = document.getElementById("loader-status");

    const stages = [
        { pct: 25, text: "Scaling 9 lab parameters...", delay: 420 },
        { pct: 55, text: "Running ensemble tree predictions...", delay: 480 },
        { pct: 85, text: "Calculating TreeSHAP attributions...", delay: 500 },
        { pct: 100, text: "Finalizing WHO / BIS audit...", delay: 380 },
    ];

    bar.style.width = "5%";
    steps.forEach((li) => (li.className = ""));

    for (let i = 0; i < stages.length; i++) {
        if (i > 0) steps[i - 1].className = "step-done";
        steps[i].className = "step-active";
        statusText.textContent = stages[i].text;
        bar.style.width = `${stages[i].pct}%`;
        await sleep(stages[i].delay);
    }
    steps[steps.length - 1].className = "step-done";
    await sleep(180);
}

// Single Sample Prediction + Live SHAP (with Satisfying Staged Loader)
document.getElementById("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const payload = {};
    formData.forEach((val, key) => {
        payload[key] = parseFloat(val);
    });

    const btn = document.getElementById("analyze-btn");
    const pdfBtn = document.getElementById("download-pdf-btn");
    const emptyState = document.getElementById("empty-state");
    const loadingState = document.getElementById("loading-state");
    const resultContent = document.getElementById("result-content");

    btn.textContent = "CALCULATING...";
    btn.disabled = true;
    pdfBtn.disabled = true;

    emptyState.classList.add("hidden");
    resultContent.classList.add("hidden");
    resultContent.classList.remove("pop-in");
    loadingState.classList.remove("hidden");

    try {
        // Run real ML prediction AND staged UI animation in parallel
        const [res] = await Promise.all([
            fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            }),
            runCalculationSequence(),
        ]);

        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed");

        lastPayload = payload;
        pdfBtn.disabled = false;
        loadingState.classList.add("hidden");
        renderSingleResult(data);
        resultContent.classList.add("pop-in");
    } catch (err) {
        loadingState.classList.add("hidden");
        emptyState.classList.remove("hidden");
        alert("Error: " + err.message);
    } finally {
        btn.textContent = "RUN POTABILITY & SHAP ANALYSIS";
        btn.disabled = false;
    }
});

function renderSingleResult(data) {
    document.getElementById("empty-state").classList.add("hidden");
    document.getElementById("result-content").classList.remove("hidden");

    const banner = document.getElementById("verdict-banner");
    banner.className = "verdict-banner " + (data.potable ? "safe" : "unsafe");
    document.getElementById("verdict-badge").textContent = data.potable
        ? "PASS · SAFE FOR CONSUMPTION"
        : "ALERT · UNSAFE FOR CONSUMPTION";
    document.getElementById("verdict-text").textContent = data.verdict;
    document.getElementById("prob-val").textContent = `${data.potable_probability}%`;
    document.getElementById("prob-fill").style.width = `${data.potable_probability}%`;
    document.getElementById("conf-val").textContent = `${data.confidence}%`;
    document.getElementById("violations-val").textContent = `${data.violations_count} / ${data.compliance.length}`;

    const violationBox = document.getElementById("violation-stat-box");
    violationBox.classList.toggle("alert-stat", data.violations_count > 0);

    // Plain-English Loud Takeaway
    const topDriver = data.shap_explanation[0];
    const driverVerb = topDriver.impact >= 0 ? "pushed safety UP" : "pulled safety DOWN";
    const signTop = topDriver.impact >= 0 ? "+" : "";
    const violatedNames = data.compliance
        .filter((c) => c.status !== "Safe")
        .map((c) => `${c.label} (${c.status})`)
        .slice(0, 3);

    const violationNote =
        data.violations_count === 0
            ? "All 9 parameters are within WHO / BIS guidelines."
            : `<strong>${data.violations_count} WHO limit violation(s)</strong> flagged: ${violatedNames.join(", ")}${data.violations_count > 3 ? ", ..." : ""}.`;

    document.getElementById("takeaway-box").innerHTML = `
        <strong>KEY XAI TAKEAWAY:</strong> The strongest ML factor was <strong>${topDriver.label}</strong>
        (SHAP <strong>${signTop}${topDriver.impact.toFixed(3)}</strong>), which ${driverVerb}. ${violationNote}
    `;

    // Render SHAP Impact Bars
    const shapContainer = document.getElementById("shap-bars");
    shapContainer.innerHTML = "";
    const maxAbs = Math.max(...data.shap_explanation.map((s) => Math.abs(s.impact)), 0.01);

    data.shap_explanation.forEach((item) => {
        const widthPct = Math.max(Math.min((Math.abs(item.impact) / maxAbs) * 100, 100), 4);
        const isPos = item.impact >= 0;
        const arrow = isPos ? "▲ +" : "▼ ";

        const row = document.createElement("div");
        row.className = "shap-row";
        row.innerHTML = `
            <span class="shap-label">${item.label}</span>
            <div class="shap-track">
                <div class="shap-fill ${isPos ? "shap-pos" : "shap-neg"}" style="width: ${widthPct}%"></div>
            </div>
            <span class="shap-score ${isPos ? "score-pos" : "score-neg"}">${arrow}${item.impact.toFixed(3)}</span>
        `;
        shapContainer.appendChild(row);
    });

    // Render WHO Compliance Table
    const tbody = document.getElementById("compliance-tbody");
    tbody.innerHTML = "";
    data.compliance.forEach((c) => {
        const isSafe = c.status === "Safe";
        const tr = document.createElement("tr");
        if (!isSafe) tr.className = "row-violation";
        tr.innerHTML = `
            <td><strong>${c.label}</strong></td>
            <td>${c.value} ${c.unit}</td>
            <td>${c.safe_range}</td>
            <td><span class="status-pill ${isSafe ? "status-safe" : "status-fail"}">${isSafe ? "WITHIN LIMIT" : c.status + " VIOLATION"}</span></td>
        `;
        tbody.appendChild(tr);
    });
}

// Download PDF Report
document.getElementById("download-pdf-btn").addEventListener("click", async () => {
    if (!lastPayload) return;
    try {
        const res = await fetch("/api/report", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(lastPayload),
        });
        if (!res.ok) throw new Error("Failed to generate PDF");
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "water_potability_report.pdf";
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.URL.revokeObjectURL(url);
    } catch (err) {
        alert("PDF Error: " + err.message);
    }
});

// Batch CSV Upload
document.getElementById("batch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("csv-file");
    if (!fileInput.files.length) return;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
        const res = await fetch("/api/batch", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Batch prediction failed");

        document.getElementById("batch-results").classList.remove("hidden");
        document.getElementById("batch-total").textContent = data.total_samples;
        document.getElementById("batch-potable").textContent = data.potable_count;
        document.getElementById("batch-non-potable").textContent = data.non_potable_count;
        document.getElementById("batch-rate").textContent = `${data.potable_rate}%`;

        const tbody = document.getElementById("batch-tbody");
        tbody.innerHTML = "";
        data.preview_rows.forEach((row) => {
            const tr = document.createElement("tr");
            if (!row.potable) tr.className = "row-violation";
            tr.innerHTML = `
                <td><strong>#${row.sample_id}</strong></td>
                <td>${row.ph}</td>
                <td>${row.Solids}</td>
                <td>${row.Turbidity}</td>
                <td><strong>${row.probability}%</strong></td>
                <td><span class="status-pill ${row.potable ? "status-safe" : "status-fail"}">${row.verdict}</span></td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        alert("Batch Error: " + err.message);
    }
});