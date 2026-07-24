// Small UX helpers — validation logic itself lives server-side per the spec.
document.addEventListener("DOMContentLoaded", () => {
  const dateInput = document.getElementById("collected_date");
  if (dateInput) {
    const today = new Date().toISOString().split("T")[0];
    dateInput.setAttribute("max", today);
  }

  const form = document.getElementById("add-sample-form");
  if (form) {
    form.addEventListener("submit", (e) => {
      const name = document.getElementById("patient_name").value.trim();
      if (!name) {
        e.preventDefault();
        alert("Patient name cannot be empty.");
      }
    });
  }
});
