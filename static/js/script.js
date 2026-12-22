
// =====================================
// AI OBJECT DETECTION - SCRIPT.JS
// =====================================


// DARK MODE
function toggleDark() {
    document.body.classList.toggle("dark");

    const isDark = document.body.classList.contains("dark");
    localStorage.setItem("darkMode", isDark ? "on" : "off");
}

// Restore dark mode
if (localStorage.getItem("darkMode") === "on") {
    document.body.classList.add("dark");
}


// =====================================
// IMAGE UPLOAD ELEMENTS
// =====================================

const dropArea = document.getElementById("dropArea");
const fileInput = document.getElementById("fileInput");


// SELECT FILE
if (dropArea && fileInput) {

    dropArea.addEventListener("click", () => {
        fileInput.click();
    });

    function showFileName(file) {
        if (!file) return;

        const heading = dropArea.querySelector("h3");

        if (heading) {
            heading.textContent = `Selected: ${file.name}`;
        }
    }

    fileInput.addEventListener("change", () => {
        showFileName(fileInput.files[0]);
    });


    // DRAG AND DROP
    dropArea.addEventListener("dragover", event => {
        event.preventDefault();
        dropArea.classList.add("dragover");
    });

    dropArea.addEventListener("dragleave", () => {
        dropArea.classList.remove("dragover");
    });

    dropArea.addEventListener("drop", event => {
        event.preventDefault();
        dropArea.classList.remove("dragover");

        const file = event.dataTransfer.files[0];

        if (file && file.type.startsWith("image/")) {
            fileInput.files = event.dataTransfer.files;
            showFileName(file);
        } else {
            alert("Please select a valid image!");
        }
    });

} else {
    console.error("Upload elements not found. Check index.html IDs.");
}


// =====================================
// UPLOAD IMAGE & DETECT OBJECTS
// =====================================

async function uploadImage() {

    if (!fileInput || !dropArea) {
        alert("Upload section not found!");
        return;
    }

    const file = fileInput.files[0];

    if (!file) {
        alert("Please select an image first!");
        return;
    }

    if (!file.type.startsWith("image/")) {
        alert("Invalid image format!");
        return;
    }

    const button = document.querySelector(".detect-btn");

    if (button) button.disabled = true;

    dropArea.classList.add("loading");

    const formData = new FormData();
    formData.append("image", file);

    try {

        const response = await fetch("/detect", {
            method: "POST",
            body: formData
        });

        const rawResponse = await response.text();

        let data;

        try {
            data = JSON.parse(rawResponse);
        } catch {
            throw new Error(
                "Server returned an invalid response. Check PowerShell."
            );
        }

        if (!response.ok) {
            throw new Error(data.error || "Detection failed");
        }

        if (!data.success || !data.image) {
            throw new Error(data.error || "Image detection failed");
        }

        const resultsSection = document.getElementById("resultsSection");
        const outputImage = document.getElementById("outputImage");

        if (!resultsSection || !outputImage) {
            throw new Error("Results section not found in index.html");
        }

        resultsSection.style.display = "block";

        outputImage.src = data.image + "?t=" + Date.now();

        window.currentFilename = data.filename;
        window.currentOutput = data.output;

        // OBJECT COUNT
        const objects = data.objects || [];
        const counts = {};

        objects.forEach(obj => {

            const name = typeof obj === "string"
                ? obj
                : obj.name;

            if (name) {
                counts[name] = (counts[name] || 0) + 1;
            }
        });

        const total = objects.length;

        const countElement = document.getElementById("count");
        const objectCountElement = document.querySelector(".object-count");

        if (countElement) {
            countElement.innerText =
                Object.entries(counts)
                    .map(([name, number]) => `${name} (${number})`)
                    .join(", ") || "No objects detected";
        }

        if (objectCountElement) {
            objectCountElement.textContent =
                `${total} object${total !== 1 ? "s" : ""} detected`;
        }

        // VOICE
        speak(objects);

        // Scroll to results
        resultsSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {

        console.error("UPLOAD ERROR:", error);
        alert(error.message);

    } finally {

        dropArea.classList.remove("loading");

        if (button) button.disabled = false;
    }
}


// =====================================
// VOICE DETECTION
// =====================================

function speak(objects) {

    if (!objects || objects.length === 0) return;

    if (!("speechSynthesis" in window)) {
        console.warn("Speech synthesis is not supported.");
        return;
    }

    const names = [
        ...new Set(
            objects.map(obj =>
                typeof obj === "string" ? obj : obj.name
            ).filter(Boolean)
        )
    ];

    if (names.length === 0) return;

    speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(
        names.join(", ") + " detected"
    );

    speech.lang = "en-US";
    speech.rate = 0.9;

    speechSynthesis.speak(speech);
}


// =====================================
// DELETE DETECTION RESULTS
// =====================================

async function closeResults() {

    if (window.currentFilename || window.currentOutput) {

        try {

            await fetch("/delete", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    filename: window.currentFilename,
                    output: window.currentOutput
                })
            });

        } catch (error) {
            console.error("Delete error:", error);
        }
    }

    const resultsSection = document.getElementById("resultsSection");
    const outputImage = document.getElementById("outputImage");

    if (resultsSection) {
        resultsSection.style.display = "none";
    }

    if (outputImage) {
        outputImage.src = "";
    }

    if (fileInput) {
        fileInput.value = "";
    }

    if (dropArea) {
        const heading = dropArea.querySelector("h3");

        if (heading) {
            heading.textContent = "Drop your image here";
        }
    }

    window.currentFilename = null;
    window.currentOutput = null;

    if ("speechSynthesis" in window) {
        speechSynthesis.cancel();
    }
}


// =====================================
// LIVE CAMERA ON / OFF
// =====================================

let cameraRunning = false;

function toggleCamera() {

    const video = document.getElementById("videoStream");
    const button = document.getElementById("cameraToggle");
    const placeholder = document.getElementById("cameraPlaceholder");
    const status = document.getElementById("cameraStatus");

    if (!video || !button) {
        console.error("Camera elements not found in index.html");
        return;
    }

    const icon = button.querySelector("i");
    const text = button.querySelector("span");

    if (!cameraRunning) {

        // START CAMERA
        cameraRunning = true;

        if (placeholder) {
            placeholder.style.display = "none";
        }

        video.style.display = "block";

        if (status) {
            status.textContent = "Connecting to camera...";
        }

        if (icon) {
            icon.className = "fas fa-video-slash";
        }

        if (text) {
            text.textContent = "Stop Camera";
        }

        button.classList.add("camera-active");

        // Flask live detection endpoint
        video.src = "/video?t=" + Date.now();

        video.onload = () => {

            if (!cameraRunning) return;

            if (status) {
                status.textContent = "Camera is ON - Detection running";
            }
        };

        video.onerror = () => {

            if (!cameraRunning) return;

            stopCamera();

            if (placeholder) {
                placeholder.textContent =
                    "Camera connection failed. Please try again.";
            }

            if (status) {
                status.textContent = "Camera connection failed";
            }
        };

    } else {

        stopCamera();
    }
}


// STOP CAMERA
function stopCamera() {

    const video = document.getElementById("videoStream");
    const button = document.getElementById("cameraToggle");
    const placeholder = document.getElementById("cameraPlaceholder");
    const status = document.getElementById("cameraStatus");

    cameraRunning = false;

    if (video) {
        video.onload = null;
        video.onerror = null;
        video.removeAttribute("src");
        video.style.display = "none";
    }

    if (placeholder) {
        placeholder.style.display = "flex";
        placeholder.textContent = "Camera is OFF";
    }

    if (button) {

        button.classList.remove("camera-active");

        const icon = button.querySelector("i");
        const text = button.querySelector("span");

        if (icon) {
            icon.className = "fas fa-camera";
        }

        if (text) {
            text.textContent = "Start Camera";
        }
    }

    if (status) {
        status.textContent = "Camera is currently off";
    }
}


// =====================================
// STOP CAMERA WHEN PAGE CLOSES
// =====================================

window.addEventListener("beforeunload", () => {

    const video = document.getElementById("videoStream");

    if (video) {
        video.removeAttribute("src");
    }

});
